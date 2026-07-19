from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from graphrag.document_processor import DocumentProcessor


def test_process_documents_raises_on_empty_input():
    processor = DocumentProcessor.__new__(DocumentProcessor)
    with pytest.raises(ValueError):
        processor.process_documents([])


def test_process_documents_stamps_node_id_metadata(monkeypatch):
    processor = DocumentProcessor.__new__(DocumentProcessor)
    processor.embeddings = MagicMock()

    from langchain_text_splitters import RecursiveCharacterTextSplitter
    processor.text_splitter = RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=0)

    fake_vector_store = MagicMock()
    monkeypatch.setattr(
        "graphrag.document_processor.FAISS.from_documents",
        lambda splits, embeddings: fake_vector_store,
    )

    docs = [Document(page_content="a" * 50)]
    splits, vector_store = processor.process_documents(docs)

    assert len(splits) > 1
    for i, split in enumerate(splits):
        assert split.metadata["node_id"] == i
    assert vector_store is fake_vector_store
