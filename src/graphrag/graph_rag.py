"""
Top-level orchestrator tying document processing, graph construction,
and querying together into one entry point.
"""
from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from .config import build_embeddings, build_llm, settings
from .document_processor import DocumentProcessor
from .knowledge_graph import KnowledgeGraph
from .logging_config import get_logger
from .models import QueryResult
from .query_engine import QueryEngine

logger = get_logger(__name__)


class GraphRAG:
    """Public API: process_documents(...) once, then query(...) as many times as needed."""

    def __init__(self):
        self.llm = build_llm()
        self.embedding_model = build_embeddings()
        self.document_processor = DocumentProcessor(self.embedding_model)
        self.knowledge_graph = KnowledgeGraph()
        self.query_engine: QueryEngine | None = None

    def process_documents(self, documents: List[Document]) -> None:
        logger.info("Processing %d input documents", len(documents))
        splits, vector_store = self.document_processor.process_documents(documents)
        self.knowledge_graph.build_graph(splits, self.llm, self.embedding_model)
        self.query_engine = QueryEngine(vector_store, self.knowledge_graph, self.llm)

    def query(self, query: str, visualize: bool = False) -> QueryResult:
        if self.query_engine is None:
            raise RuntimeError("Call process_documents(...) before query(...)")

        result = self.query_engine.query(query)

        if visualize and settings.enable_visualization and result.traversal_path:
            from .visualizer import Visualizer  # deferred import: matplotlib is optional

            Visualizer.visualize_traversal(self.knowledge_graph.graph, result.traversal_path)

        return result

    def __getstate__(self):
        # Ollama's chat/embeddings clients hold an httpx client with a thread
        # lock, which pickle can't serialize. Drop them here; __setstate__
        # rebuilds fresh ones on load instead of persisting live connections.
        state = self.__dict__.copy()
        state["llm"] = None
        state["embedding_model"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.llm = build_llm()
        self.embedding_model = build_embeddings()
