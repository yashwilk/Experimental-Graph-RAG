#!/usr/bin/env python
"""
Query a previously built GraphRAG index.

Usage:
    python scripts/run_query.py --index data/graph_index.pkl --query "What causes climate change?"
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphrag.logging_config import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query a GraphRAG index.")
    parser.add_argument("--index", default="data/graph_index.pkl", help="Path to pickled index")
    parser.add_argument("--query", required=True, help="The question to ask")
    parser.add_argument("--visualize", action="store_true", help="Show the traversal plot")
    args = parser.parse_args()

    index_path = Path(args.index)
    if not index_path.exists():
        raise FileNotFoundError(f"Index not found at {index_path}. Run build_index.py first.")

    with index_path.open("rb") as f:
        rag = pickle.load(f)

    result = rag.query(args.query, visualize=args.visualize)

    print("\n--- ANSWER ---")
    print(result.answer)
    print("\n--- STATS ---")
    print(f"Steps taken:      {result.steps_taken}")
    print(f"LLM calls made:   {result.llm_calls_made}")
    print(f"Context truncated:{result.context_truncated}")
    print(f"Traversal path:   {result.traversal_path}")


if __name__ == "__main__":
    main()
