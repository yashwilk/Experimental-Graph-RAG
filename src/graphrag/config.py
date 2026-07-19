"""
Central configuration for the GraphRAG system.

All tunables live here so behavior can be changed via environment
variables without touching code. Loaded once and imported everywhere.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    val = os.getenv(name)
    return float(val) if val is not None else default


def _get_int(name: str, default: int) -> int:
    val = os.getenv(name)
    return int(val) if val is not None else default


@dataclass(frozen=True)
class Settings:
    # LLM
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama3.2"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    )
    llm_temperature: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.0))

    # Chunking
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 200))

    # Graph construction
    edge_similarity_threshold: float = field(
        default_factory=lambda: _get_float("EDGE_SIMILARITY_THRESHOLD", 0.8)
    )
    edge_weight_alpha: float = field(default_factory=lambda: _get_float("EDGE_WEIGHT_ALPHA", 0.7))
    edge_weight_beta: float = field(default_factory=lambda: _get_float("EDGE_WEIGHT_BETA", 0.3))

    # Traversal / query engine safety limits — the part the notebook skips
    max_context_length_chars: int = field(
        default_factory=lambda: _get_int("MAX_CONTEXT_LENGTH_CHARS", 8000)
    )
    max_traversal_steps: int = field(default_factory=lambda: _get_int("MAX_TRAVERSAL_STEPS", 25))
    max_llm_answer_checks: int = field(default_factory=lambda: _get_int("MAX_LLM_ANSWER_CHECKS", 15))
    retrieval_top_k: int = field(default_factory=lambda: _get_int("RETRIEVAL_TOP_K", 5))

    # Reliability
    llm_max_retries: int = field(default_factory=lambda: _get_int("LLM_MAX_RETRIES", 3))
    llm_retry_backoff_seconds: float = field(
        default_factory=lambda: _get_float("LLM_RETRY_BACKOFF_SECONDS", 1.5)
    )

    # Observability
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    enable_visualization: bool = field(default_factory=lambda: _get_bool("ENABLE_VISUALIZATION", False))


settings = Settings()


def build_llm() -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        model=settings.llm_model,
    )


def build_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(base_url=settings.ollama_base_url, model=settings.embedding_model)
