import sys
from pathlib import Path

import networkx as nx
import pytest
from nltk.stem import WordNetLemmatizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphrag.knowledge_graph import KnowledgeGraph  # noqa: E402


@pytest.fixture
def simple_graph() -> KnowledgeGraph:
    """A tiny 4-node graph with known edges/weights for deterministic traversal tests."""
    kg = KnowledgeGraph.__new__(KnowledgeGraph)  # bypass __init__ (skips spaCy load)
    kg.graph = nx.Graph()
    kg.concept_cache = {}
    kg.edges_threshold = 0.8
    kg.lemmatizer = WordNetLemmatizer()

    kg.graph.add_node(0, content="Climate change is driven by greenhouse gas emissions.",
                       concepts=["climate change", "greenhouse gas"])
    kg.graph.add_node(1, content="Greenhouse gases trap heat in the atmosphere.",
                       concepts=["greenhouse gas", "atmosphere"])
    kg.graph.add_node(2, content="Deforestation reduces carbon absorption.",
                       concepts=["deforestation", "carbon"])
    kg.graph.add_node(3, content="Renewable energy reduces emissions.",
                       concepts=["renewable energy", "emissions"])

    kg.graph.add_edge(0, 1, weight=0.9, similarity=0.9, shared_concepts=["greenhouse gas"])
    kg.graph.add_edge(1, 2, weight=0.4, similarity=0.4, shared_concepts=[])
    kg.graph.add_edge(0, 3, weight=0.6, similarity=0.6, shared_concepts=[])

    return kg


class FakeLLMResponse:
    def __init__(self, is_complete: bool, answer: str):
        self.is_complete = is_complete
        self.answer = answer


class FakeAnswerCheckChain:
    """Stand-in for `prompt | llm.with_structured_output(AnswerCheck)`."""

    def __init__(self, complete_after: int = 2):
        self.calls = 0
        self.complete_after = complete_after

    def invoke(self, inputs: dict):
        self.calls += 1
        is_complete = self.calls >= self.complete_after
        answer = "The main driver is greenhouse gas emissions." if is_complete else ""
        return FakeLLMResponse(is_complete, answer)
