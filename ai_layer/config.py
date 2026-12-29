"""Centralized configuration for the Document Intelligence Assistant RAG stack."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class RAGConfig(BaseModel):
    """Runtime settings for parsing, chunking, embeddings, FAISS, and generation."""

    project_root: Path = Field(default=PROJECT_ROOT)
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    uploads_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")
    indexes_dir: Path = Field(default=PROJECT_ROOT / "data" / "indexes")
    sample_docs_dir: Path = Field(default=PROJECT_ROOT / "data" / "sample_docs")
    reports_dir: Path = Field(default=PROJECT_ROOT / "data" / "reports")

    # Embeddings
    embedding_provider: Literal["huggingface", "openai"] = Field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()  # type: ignore[arg-type]
    )
    hf_embedding_model: str = Field(
        default_factory=lambda: os.getenv(
            "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    openai_embedding_model: str = Field(
        default_factory=lambda: os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
    )

    # Generation LLM
    llm_provider: Literal["auto", "openai", "local_extractive"] = Field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower()  # type: ignore[arg-type]
    )
    openai_chat_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    )
    openai_api_key: str | None = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or None
    )

    # Chunking & retrieval defaults
    default_chunk_size: int = Field(
        default_factory=lambda: int(os.getenv("DEFAULT_CHUNK_SIZE", "512"))
    )
    default_overlap_pct: int = Field(
        default_factory=lambda: int(os.getenv("DEFAULT_OVERLAP_PCT", "10"))
    )
    default_top_k: int = Field(
        default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "4"))
    )
    default_similarity_threshold: float = Field(
        default_factory=lambda: float(os.getenv("DEFAULT_SIMILARITY_THRESHOLD", "0.35"))
    )

    # Chunking Lab standard grid (from specification)
    lab_chunk_sizes: list[int] = Field(default_factory=lambda: [256, 512, 1024])
    lab_overlap_pcts: list[int] = Field(default_factory=lambda: [0, 10, 20])

    # Refusal message template
    refusal_message: str = (
        "I don't know based on the uploaded document. The retrieved passages did not "
        "meet the minimum similarity threshold required to answer reliably without guessing."
    )

    def ensure_directories(self) -> None:
        for d in (
            self.data_dir,
            self.uploads_dir,
            self.indexes_dir,
            self.sample_docs_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_config() -> RAGConfig:
    cfg = RAGConfig()
    cfg.ensure_directories()
    return cfg
