"""
Builds an in-memory knowledge graph (networkx) from document chunks:
nodes = chunks, edges = semantic similarity + shared concepts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Set

import networkx as nx
import numpy as np
import spacy
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from .config import settings
from .logging_config import get_logger
from .models import Concepts

logger = get_logger(__name__)


class KnowledgeGraph:
    """Graph of document chunks connected by semantic similarity and shared concepts."""

    def __init__(self):
        self.graph = nx.Graph()
        self.lemmatizer = WordNetLemmatizer()
        self.concept_cache: Dict[str, List[str]] = {}
        self.nlp = self._load_spacy_model()
        self.edges_threshold = settings.edge_similarity_threshold

    @staticmethod
    def _load_spacy_model():
        try:
            return spacy.load("en_core_web_sm")
        except OSError as exc:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' is not installed. "
                "Run: python -m spacy download en_core_web_sm"
            ) from exc

    def build_graph(self, splits: List[Document], llm, embedding_model) -> None:
        """Full graph-build pipeline: nodes -> embeddings -> concepts -> edges."""
        self._add_nodes(splits)
        embeddings = self._create_embeddings(splits, embedding_model)
        self._extract_concepts(splits, llm)
        self._add_edges(embeddings)
        logger.info(
            "Graph built: %d nodes, %d edges",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )

    def _add_nodes(self, splits: List[Document]) -> None:
        # node id == chunk index, matching the node_id stamped in DocumentProcessor
        for i, split in enumerate(splits):
            self.graph.add_node(i, content=split.page_content)

    def _create_embeddings(self, splits: List[Document], embedding_model) -> np.ndarray:
        texts = [split.page_content for split in splits]
        return np.array(embedding_model.embed_documents(texts))

    def _compute_similarities(self, embeddings: np.ndarray) -> np.ndarray:
        return cosine_similarity(embeddings)

    def _extract_concepts_and_entities(self, content: str, llm) -> List[str]:
        if content in self.concept_cache:
            return self.concept_cache[content]

        doc = self.nlp(content)
        named_entities = [
            ent.text for ent in doc.ents if ent.label_ in ("PERSON", "ORG", "GPE", "WORK_OF_ART")
        ]

        concept_extraction_prompt = PromptTemplate(
            input_variables=["text"],
            template=(
                "Extract key concepts (excluding named entities) from the following "
                "text:\n\n{text}\n\nKey concepts:"
            ),
        )
        concept_chain = concept_extraction_prompt | llm.with_structured_output(Concepts)
        try:
            general_concepts = concept_chain.invoke({"text": content}).concepts_list
        except Exception:
            logger.exception("Concept extraction failed for a chunk; continuing with entities only")
            general_concepts = []

        all_concepts = list(set(named_entities + general_concepts))
        self.concept_cache[content] = all_concepts
        return all_concepts

    def _extract_concepts(self, splits: List[Document], llm) -> None:
        with ThreadPoolExecutor() as executor:
            future_to_node = {
                executor.submit(self._extract_concepts_and_entities, split.page_content, llm): i
                for i, split in enumerate(splits)
            }
            for future in tqdm(
                as_completed(future_to_node), total=len(splits), desc="Extracting concepts"
            ):
                node = future_to_node[future]
                self.graph.nodes[node]["concepts"] = future.result()

    def _add_edges(self, embeddings: np.ndarray) -> None:
        similarity_matrix = self._compute_similarities(embeddings)
        num_nodes = len(self.graph.nodes)

        for node1 in tqdm(range(num_nodes), desc="Adding edges"):
            for node2 in range(node1 + 1, num_nodes):
                similarity_score = similarity_matrix[node1][node2]
                if similarity_score > self.edges_threshold:
                    shared_concepts = set(self.graph.nodes[node1].get("concepts", [])) & set(
                        self.graph.nodes[node2].get("concepts", [])
                    )
                    edge_weight = self._calculate_edge_weight(
                        node1, node2, similarity_score, shared_concepts
                    )
                    self.graph.add_edge(
                        node1,
                        node2,
                        weight=edge_weight,
                        similarity=float(similarity_score),
                        shared_concepts=list(shared_concepts),
                    )

    def _calculate_edge_weight(
        self,
        node1: int,
        node2: int,
        similarity_score: float,
        shared_concepts: Set[str],
        alpha: float | None = None,
        beta: float | None = None,
    ) -> float:
        alpha = settings.edge_weight_alpha if alpha is None else alpha
        beta = settings.edge_weight_beta if beta is None else beta

        c1 = len(self.graph.nodes[node1].get("concepts", []))
        c2 = len(self.graph.nodes[node2].get("concepts", []))
        max_possible_shared = min(c1, c2)
        normalized_shared = len(shared_concepts) / max_possible_shared if max_possible_shared > 0 else 0
        return alpha * similarity_score + beta * normalized_shared

    def lemmatize_concept(self, concept: str) -> str:
        return " ".join(self.lemmatizer.lemmatize(word) for word in concept.lower().split())
