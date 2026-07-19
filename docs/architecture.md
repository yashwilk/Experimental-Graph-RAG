# Architecture

## Pipeline

```
PDF/text documents
        │
        ▼
DocumentProcessor          (chunk + embed, stamps stable node_id on each chunk)
        │
        ▼
KnowledgeGraph.build_graph
   ├── _add_nodes             one graph node per chunk
   ├── _create_embeddings     embed all chunks
   ├── _extract_concepts      spaCy NER + LLM concept extraction (threaded, cached)
   └── _add_edges             cosine similarity + shared-concept edge weighting
        │
        ▼
QueryEngine.query(question)
   ├── _retrieve_relevant_documents   vector retriever + LLM contextual compression
   ├── _expand_context                Dijkstra-style adaptive traversal:
   │        - seeds from retrieved docs (via stable node_id, not text matching)
   │        - explores strongest edges first
   │        - LLM checks after each node: "is this a complete answer yet?"
   │        - capped by MAX_TRAVERSAL_STEPS and MAX_LLM_ANSWER_CHECKS
   │        - context capped by MAX_CONTEXT_LENGTH_CHARS
   └── _generate_fallback_answer      if traversal exhausts without an early "complete"
        │
        ▼
     QueryResult (answer, traversal_path, stats)
```

## Design decisions and why

| Decision | Reason |
|---|---|
| Stable `node_id` stamped on chunks before embedding | The original notebook matched a FAISS hit back to a graph node by comparing raw text content, which breaks on duplicate/boilerplate chunks and throws on `StopIteration`. ID-based lookup is O(1) and unambiguous. |
| `MAX_TRAVERSAL_STEPS` / `MAX_LLM_ANSWER_CHECKS` caps | Without them, a densely connected graph plus an answer-check that never resolves "complete" can traverse (and call the LLM) indefinitely. |
| `MAX_CONTEXT_LENGTH_CHARS` enforced in `_truncate_context` | The original notebook tracked `max_context_length` but never used it — context could exceed the model's window before the completeness check ever ran. |
| `_answer_check_cache` | Repeated `(query, context)` pairs (common during traversal) shouldn't cost a second LLM call. |
| `tenacity` retries on LLM/vector-store calls | Transient API failures shouldn't kill an entire multi-step traversal. |
| Structured logging (`logging_config.py`) instead of `print()` | Needed for real observability — log levels, timestamps, and integration with any log aggregator. |
| `Visualizer` fully decoupled, matplotlib imported lazily | Production API paths shouldn't import plotting libraries or fail if they're missing. |
| `Settings` dataclass reading from env vars | Every tunable (thresholds, caps, model name) is changeable without a code change or redeploy. |

## Known limitations (be upfront about these)

- **`langchain-community` (source of the FAISS integration used here) was archived by LangChain in June 2026** and is no longer maintained. It still works today and is the only functional FAISS integration at time of writing — the reserved `langchain-faiss` PyPI package is an empty stub, not a real replacement yet. Pin your `langchain-community` version in production and watch for a maintained successor; swapping the vector store implementation is isolated to `document_processor.py` and `query_engine.py`, so migrating later is a small, contained change.
- Graph and vector index are in-memory / pickled to disk — fine for a single-node prototype, not for horizontal scaling. For real production scale, swap `KnowledgeGraph`'s networkx graph for Neo4j and the FAISS store for Qdrant/pgvector.
- Edge construction is O(n²) over chunk pairs (`_add_edges`) — fine for a few thousand chunks, will not scale to a large corpus without an ANN-based neighbor search instead of a full similarity matrix.
- No incremental indexing — adding new documents currently means rebuilding the whole graph.
- No authentication/rate-limiting layer — add one before exposing `scripts/run_query.py`'s logic behind a public API.
