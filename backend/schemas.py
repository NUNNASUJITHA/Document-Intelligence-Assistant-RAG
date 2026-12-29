"""API request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ai_layer.models import (
    ChunkingLabResult,
    DocumentInfo,
    EvalQuestion,
    EvalSummaryReport,
    RAGResponse,
)


class HealthResponse(BaseModel):
    status: str = "ok"
    embedding_provider: str
    embedding_model: str
    llm_mode: str
    indexed_documents: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class LoadSampleRequest(BaseModel):
    chunk_size: int = Field(default=512, ge=64, le=4096)
    overlap_pct: int = Field(default=10, ge=0, le=50)
    embedding_provider: Literal["huggingface", "openai"] | None = None
    openai_api_key: str | None = None


class QueryRequest(BaseModel):
    doc_id: str
    question: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=12)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    llm_provider: Literal["auto", "openai", "local_extractive"] | None = None
    openai_api_key: str | None = None
    openai_model: str | None = None


class ChunkingLabRequest(BaseModel):
    doc_id: str
    questions: list[str] = Field(min_length=1, max_length=15)
    chunk_sizes: list[int] = Field(default_factory=lambda: [256, 512, 1024])
    overlap_pcts: list[int] = Field(default_factory=lambda: [0, 10, 20])
    top_k: int = Field(default=4, ge=1, le=10)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    embedding_provider: Literal["huggingface", "openai"] | None = None
    llm_provider: Literal["auto", "openai", "local_extractive"] | None = None
    openai_api_key: str | None = None


class EvaluationRunRequest(BaseModel):
    doc_id: str | None = None
    chunk_sizes: list[int] = Field(default_factory=lambda: [256, 512, 1024])
    overlap_pcts: list[int] = Field(default_factory=lambda: [0, 10, 20])
    top_k: int = Field(default=4, ge=1, le=10)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    embedding_provider: Literal["huggingface", "openai"] | None = None
    llm_provider: Literal["auto", "openai", "local_extractive"] | None = None
    openai_api_key: str | None = None


class DocumentChunksResponse(BaseModel):
    doc_id: str
    filename: str
    total_chunks: int
    chunks: list[dict]


class GoldSetResponse(BaseModel):
    total: int
    in_scope_count: int
    out_of_scope_count: int
    questions: list[EvalQuestion]


__all__ = [
    "HealthResponse",
    "DocumentListResponse",
    "LoadSampleRequest",
    "QueryRequest",
    "ChunkingLabRequest",
    "EvaluationRunRequest",
    "DocumentChunksResponse",
    "GoldSetResponse",
    "DocumentInfo",
    "RAGResponse",
    "ChunkingLabResult",
    "EvalSummaryReport",
]
