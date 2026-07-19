from unittest.mock import MagicMock

from graphrag.query_engine import QueryEngine
from tests.conftest import FakeAnswerCheckChain


def make_engine(simple_graph, complete_after=2, max_steps=25, max_llm_calls=15):
    """Construct a QueryEngine without going through the real __init__ (no live LLM/vector store)."""
    engine = QueryEngine.__new__(QueryEngine)
    engine.vector_store = MagicMock()
    engine.knowledge_graph = simple_graph
    engine.llm = MagicMock()
    engine.max_context_length = 8000
    engine.max_steps = max_steps
    engine.max_llm_calls = max_llm_calls
    engine.answer_check_chain = FakeAnswerCheckChain(complete_after=complete_after)
    engine._answer_check_cache = {}
    engine._llm_calls_made = 0
    return engine


def test_check_answer_uses_cache_for_identical_query_context(simple_graph):
    engine = make_engine(simple_graph, complete_after=1)
    result1 = engine._check_answer("q", "context")
    result2 = engine._check_answer("q", "context")
    assert result1 == result2
    assert engine.answer_check_chain.calls == 1  # second call hit the cache, not the "LLM"


def test_check_answer_respects_max_llm_calls_cap(simple_graph):
    engine = make_engine(simple_graph, complete_after=100, max_llm_calls=2)
    engine._check_answer("q", "context A")
    engine._check_answer("q", "context B")
    is_complete, answer = engine._check_answer("q", "context C")
    assert is_complete is False
    assert engine.answer_check_chain.calls == 2  # third call was blocked by the cap


def test_truncate_context_respects_max_length(simple_graph):
    engine = make_engine(simple_graph)
    engine.max_context_length = 10
    truncated, was_truncated = engine._truncate_context("a" * 50)
    assert len(truncated) == 10
    assert was_truncated is True


def test_truncate_context_noop_when_under_limit(simple_graph):
    engine = make_engine(simple_graph)
    engine.max_context_length = 100
    truncated, was_truncated = engine._truncate_context("short text")
    assert truncated == "short text"
    assert was_truncated is False


def test_expand_context_stops_traversal_at_max_steps(simple_graph):
    """With an answer check that never completes, traversal must still terminate."""
    engine = make_engine(simple_graph, complete_after=10_000, max_steps=2)

    fake_doc = MagicMock()
    fake_doc.page_content = simple_graph.graph.nodes[0]["content"]

    # Mock vector_store to always resolve back to node 0's neighbors deterministically
    def fake_similarity_search(content, k=1):
        matched = MagicMock()
        matched.metadata = {"node_id": 0}
        return [(matched, 0.1)]

    engine.vector_store.similarity_search_with_score.side_effect = fake_similarity_search
    engine._generate_fallback_answer = MagicMock(return_value="fallback answer")

    result = engine._expand_context("what causes climate change?", [fake_doc])

    assert result.steps_taken <= 2
    assert result.answer == "fallback answer"
