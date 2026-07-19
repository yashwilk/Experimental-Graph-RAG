Traditional retrieval-augmented generation systems often struggle with maintaining context over long documents and making connections between related pieces of information. GraphRAG addresses these limitations by:

- Representing knowledge as an interconnected graph, allowing for better preservation of relationships between concepts.
- Enabling more intelligent traversal of information during the query process.
- Providing a visual representation of how information is connected and accessed during the answering process.

## Project layout

```
scripts/
├── build_index.py                # load a PDF, build the graph, pickle it to disk
└── run_query.py                  # load a pickled index and answer a query
data/                             # source documents (e.g. Understanding_Climate_Change.pdf)
src/graphrag/                     # the package
├── config.py                     # Settings dataclass: env vars, build_llm()/build_embeddings()
├── models.py                     # Concepts, AnswerCheck (pydantic), QueryResult
├── document_processor.py         # DocumentProcessor: chunking + FAISS vector store
├── knowledge_graph.py            # KnowledgeGraph: nodes, concept extraction, edges
├── query_engine.py               # QueryEngine: retrieval + graph traversal + answer
├── visualizer.py                 # Visualizer: plots the traversal path
├── logging_config.py             # structured logging setup
└── graph_rag.py                  # GraphRAG: orchestrates all of the above
tests/                            # pytest suite
helper/                           # trimmed reference files (RAG_TECHNIQUES)
```

Run it with:

```
python scripts/build_index.py --source data/Understanding_Climate_Change.pdf
python scripts/run_query.py --query "What is the main cause of climate change?"
```

Models run locally via [Ollama](https://ollama.com) — chat with `qwen2.5:7b`, embeddings with `nomic-embed-text`. No API keys required.

## Pipeline steps

1. **Document processing** (`DocumentProcessor`) — loads the source PDF and splits it into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`), then embeds each chunk and builds a FAISS vector store.
2. **Knowledge graph construction** (`KnowledgeGraph`) — adds one graph node per chunk, extracts concepts/entities per chunk (spaCy NER + LLM, multi-threaded), then adds a weighted edge between any two chunks whose embeddings are similar enough (cosine similarity > 0.8), weighted by a mix of embedding similarity and shared concepts.
3. **Query & graph traversal** (`QueryEngine`) — retrieves the most relevant chunks for the query (compressed via an LLM extractor), seeds a priority queue from the closest graph nodes, then does a Dijkstra-like traversal outward through connected nodes — expanding the context and checking after each node whether the accumulated context already answers the query.
4. **Answer generation** — if traversal finds a complete answer early, that's returned; otherwise the LLM generates a final answer from everything gathered.
5. **Visualization** (`Visualizer`) — plots the full graph with the traversal path highlighted (start node in green, end node in red, path as dashed arrows).

## Example run

Query:
> What is the main cause of climate change?

Final answer:
> The main cause of recent climate change is the increase in greenhouse gases, particularly those emitted by human activities such as burning fossil fuels, deforestation, and industrial processes. These activities have led to a rise in global temperatures, sea levels, and an increase in extreme weather events.

Traversal visualization:

![Graph traversal flow](output/graph_visualization.png)

*(Save the traversal screenshot to `output/graph_visualization.png` for this image to render — see note below.)*
