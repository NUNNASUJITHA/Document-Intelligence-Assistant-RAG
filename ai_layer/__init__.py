"""AI Layer for Document Intelligence Assistant — RAG."""

from .config import RAGConfig, get_config
from .models import (
    ChunkingExperimentConfig,
    ChunkingLabResult,
    ChunkMetadata,
    DocumentInfo,
    EvalQuestion,
    EvalQuestionResult,
    EvalSummaryReport,
    ParsedPage,
    RAGResponse,
    RetrievedChunk,
)

__all__ = [
    "RAGConfig",
    "get_config",
    "ChunkMetadata",
    "ParsedPage",
    "DocumentInfo",
    "RetrievedChunk",
    "RAGResponse",
    "ChunkingExperimentConfig",
    "ChunkingLabResult",
    "EvalQuestion",
    "EvalQuestionResult",
    "EvalSummaryReport",
]
