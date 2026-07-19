"""
Adaptive graph-traversal query engine.

This is a hardened version of the Dijkstra-style traversal from the
original notebook. Same core idea — expand from the most relevant
seed nodes, following the strongest edges first, stopping as soon as
the LLM confirms the answer is complete — but with the safety rails a
notebook doesn't need and production does:

  * hard caps on traversal steps and LLM calls (no runaway loops)
  * context length enforcement (no blowing the model's context window)
  * node lookup by stable ID instead of raw text-content comparison
  * retries with backoff on LLM/vector-store calls
  * an in-memory cache for repeated answer-completeness checks
  * structured logging instead of print()
"""
from __future__ import annotations

import copy
import heapq
from typing import Dict, List, Tuple

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.prompts import PromptTemplate
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import build_embeddings, build_llm, settings
from .knowledge_graph import KnowledgeGraph
from .logging_config import get_logger
from .models import AnswerCheck, QueryResult

logger = get_logger(__name__)


class QueryEngine:
    def __init__(self, vector_store, knowledge_graph: KnowledgeGraph, llm):
        self.vector_store = vector_store
        self.knowledge_graph = knowledge_graph
        self.llm = llm
        self.max_context_length = settings.max_context_length_chars
        self.max_steps = settings.max_traversal_steps
        self.max_llm_calls = settings.max_llm_answer_checks
        self.answer_check_chain = self._create_answer_check_chain()
        self._answer_check_cache: Dict[Tuple[str, str], Tuple[bool, str]] = {}
        self._llm_calls_made = 0

    def _create_answer_check_chain(self):
        answer_check_prompt = PromptTemplate(
            input_variables=["query", "context"],
            template=(
                "Given the query: '{query}'\n\n"
                "And the current context:\n{context}\n\n"
                "Does this context provide a complete answer to the query? "
                "If yes, provide the answer. If no, state that the answer is incomplete."
            ),
        )
        return answer_check_prompt | self.llm.with_structured_output(AnswerCheck)

    @retry(
        stop=stop_after_attempt(settings.llm_max_retries),
        wait=wait_exponential(multiplier=settings.llm_retry_backoff_seconds, min=1, max=10),
    )
    def _check_answer(self, query: str, context: str) -> Tuple[bool, str]:
        """Ask the LLM if the context fully answers the query. Cached + retried + capped."""
        cache_key = (query, context)
        if cache_key in self._answer_check_cache:
            return self._answer_check_cache[cache_key]

        if self._llm_calls_made >= self.max_llm_calls:
            logger.warning("Hit max_llm_answer_checks (%d); stopping early checks", self.max_llm_calls)
            return False, ""

        self._llm_calls_made += 1
        response: AnswerCheck = self.answer_check_chain.invoke({"query": query, "context": context})
        result = (response.is_complete, response.answer)
        self._answer_check_cache[cache_key] = result
        return result

    def _truncate_context(self, context: str) -> Tuple[str, bool]:
        if len(context) <= self.max_context_length:
            return context, False
        logger.warning(
            "Context length %d exceeds max %d; truncating", len(context), self.max_context_length
        )
        return context[: self.max_context_length], True

    @retry(
        stop=stop_after_attempt(settings.llm_max_retries),
        wait=wait_exponential(multiplier=settings.llm_retry_backoff_seconds, min=1, max=8),
    )
    def _find_seed_node(self, doc_content: str) -> tuple[int, float] | None:
        """Map a retrieved chunk back to its graph node via stable node_id metadata."""
        hits = self.vector_store.similarity_search_with_score(doc_content, k=1)
        if not hits:
            return None
        matched_doc, distance_score = hits[0]
        node_id = matched_doc.metadata.get("node_id")
        if node_id is None:
            logger.warning("Vector store hit missing node_id metadata; skipping seed")
            return None
        return node_id, distance_score

    def _expand_context(self, query: str, relevant_docs) -> QueryResult:
        expanded_context = ""
        traversal_path: List[int] = []
        visited_concepts = set()
        filtered_content: Dict[int, str] = {}
        final_answer = ""
        context_truncated = False

        priority_queue: List[Tuple[float, int]] = []
        distances: Dict[int, float] = {}

        logger.info("Seeding traversal from %d relevant documents", len(relevant_docs))

        for doc in relevant_docs:
            seed = self._find_seed_node(doc.page_content)
            if seed is None:
                continue
            node_id, distance_score = seed
            heapq.heappush(priority_queue, (distance_score, node_id))
            distances[node_id] = distance_score

        steps = 0
        while priority_queue and steps < self.max_steps:
            current_priority, current_node = heapq.heappop(priority_queue)

            if current_priority > distances.get(current_node, float("inf")):
                continue
            if current_node in traversal_path:
                continue

            steps += 1
            traversal_path.append(current_node)

            node_data = self.knowledge_graph.graph.nodes[current_node]
            node_content = node_data.get("content", "")
            node_concepts = node_data.get("concepts", [])

            filtered_content[current_node] = node_content
            expanded_context = f"{expanded_context}\n{node_content}" if expanded_context else node_content
            expanded_context, context_truncated = self._truncate_context(expanded_context)

            logger.debug("Step %d - node %s | concepts=%s", steps, current_node, node_concepts[:5])

            is_complete, answer = self._check_answer(query, expanded_context)
            if is_complete:
                final_answer = answer
                break

            node_concepts_set = {self.knowledge_graph.lemmatize_concept(c) for c in node_concepts}
            if node_concepts_set.issubset(visited_concepts):
                continue
            visited_concepts.update(node_concepts_set)

            for neighbor in self.knowledge_graph.graph.neighbors(current_node):
                edge_weight = self.knowledge_graph.graph[current_node][neighbor].get("weight", 1e-6)
                edge_weight = max(edge_weight, 1e-6)  # avoid divide-by-zero
                distance = current_priority + (1 / edge_weight)
                if distance < distances.get(neighbor, float("inf")):
                    distances[neighbor] = distance
                    heapq.heappush(priority_queue, (distance, neighbor))

        if steps >= self.max_steps:
            logger.warning("Traversal hit max_steps cap (%d) before an answer was confirmed", self.max_steps)

        if not final_answer:
            final_answer = self._generate_fallback_answer(query, expanded_context)

        return QueryResult(
            answer=final_answer,
            traversal_path=traversal_path,
            filtered_content=filtered_content,
            steps_taken=steps,
            llm_calls_made=self._llm_calls_made,
            context_truncated=context_truncated,
        )

    @retry(
        stop=stop_after_attempt(settings.llm_max_retries),
        wait=wait_exponential(multiplier=settings.llm_retry_backoff_seconds, min=1, max=10),
    )
    def _generate_fallback_answer(self, query: str, context: str) -> str:
        logger.info("No early-stop answer found; generating final answer from accumulated context")
        response_prompt = PromptTemplate(
            input_variables=["query", "context"],
            template="Based on the following context, please answer the query.\n\nContext: {context}\n\nQuery: {query}\n\nAnswer:",
        )
        response_chain = response_prompt | self.llm
        result = response_chain.invoke({"query": query, "context": context})
        return result.content if hasattr(result, "content") else str(result)

    def query(self, query: str) -> QueryResult:
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        self._llm_calls_made = 0
        relevant_docs = self._retrieve_relevant_documents(query)
        if not relevant_docs:
            logger.warning("No relevant documents retrieved for query")
            return QueryResult(answer="I couldn't find relevant information to answer this query.")

        result = self._expand_context(query, relevant_docs)
        logger.info(
            "Query complete: %d steps, %d LLM calls, truncated=%s",
            result.steps_taken,
            result.llm_calls_made,
            result.context_truncated,
        )
        return result

    def _retrieve_relevant_documents(self, query: str):
        retriever = self.vector_store.as_retriever(search_kwargs={"k": settings.retrieval_top_k})
        compressor = LLMChainExtractor.from_llm(self.llm)
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor, base_retriever=retriever
        )
        return compression_retriever.invoke(query)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["llm"] = None
        state["answer_check_chain"] = None

        # FAISS keeps a reference to the (unpicklable) embeddings client on
        # `embedding_function`; swap in a shallow copy with that stripped so
        # the live vector store used by this process is left untouched.
        vector_store_copy = copy.copy(state["vector_store"])
        vector_store_copy.embedding_function = None
        state["vector_store"] = vector_store_copy
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.llm = build_llm()
        self.vector_store.embedding_function = build_embeddings()
        self.answer_check_chain = self._create_answer_check_chain()
