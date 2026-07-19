#!/usr/bin/env python
"""
Build a GraphRAG knowledge graph from a source PDF and pickle it to disk
so `run_query.py` (or an API server) can load it without re-indexing.

Usage:
    python scripts/build_index.py --source data/Understanding_Climate_Change.pdf --limit 10
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_community.document_loaders import PyPDFLoader  # noqa: E402

from graphrag import GraphRAG  # noqa: E402
from graphrag.logging_config import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a GraphRAG index from a PDF.")
    parser.add_argument("--source", required=True, help="Path to the source PDF")
    parser.add_argument("--limit", type=int, default=None, help="Optional: limit number of pages")
    parser.add_argument("--out", default="data/graph_index.pkl", help="Output pickle path")
    args = parser.parse_args()

    source_path = Path(args.source)
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    logger.info("Loading documents from %s", source_path)
    loader = PyPDFLoader(str(source_path))
    documents = loader.load()
    if args.limit:
        documents = documents[: args.limit]

    rag = GraphRAG()
    rag.process_documents(documents)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(rag, f)

    logger.info("Index built and saved to %s", out_path)


if __name__ == "__main__":
    main()
