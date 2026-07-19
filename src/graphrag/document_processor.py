"""
Splits raw documents into chunks and builds a FAISS vector store.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import build_embeddings, settings
from .logging_config import get_logger

logger = get_logger(__name__)


class DocumentProcessor:
    """Chunks documents and embeds them into a searchable vector store."""

    def __init__(self, embeddings: OllamaEmbeddings | None = None):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.embeddings = embeddings or build_embeddings()

    def process_documents(self, documents: List[Document]) -> Tuple[List[Document], FAISS]:
        """Split documents into chunks and build a FAISS index over them."""
        if not documents:
            raise ValueError("process_documents received an empty document list")

        splits = self.text_splitter.split_documents(documents)
        logger.info("Split %d documents into %d chunks", len(documents), len(splits))

        # Stamp each chunk with a stable node_id up front. This is what lets the
        # query engine map a FAISS hit back to a graph node by ID lookup instead
        # of comparing raw text content (which breaks on duplicate/boilerplate text).
        for i, split in enumerate(splits):
            split.metadata["node_id"] = i

        vector_store = FAISS.from_documents(splits, self.embeddings)
        return splits, vector_store

    def create_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed a list of texts in batches (avoids single giant API calls)."""
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_embeddings.extend(self.embeddings.embed_documents(batch))
        return np.array(all_embeddings)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["embeddings"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.embeddings = build_embeddings()
