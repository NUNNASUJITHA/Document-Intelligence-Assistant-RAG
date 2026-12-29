"""Pydantic domain models shared across the AI layer, Backend, and Frontend."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ParsedBlock(BaseModel):
    """A layout block extracted from a PDF page via PyMuPDF."""

    text: str
    block_type: Literal["heading", "paragraph", "list", "table"] = "paragraph"
    font_size: float = 11.0
    is_bold: bool = False
    bbox: list[float] = Field(default_factory=list)


class ParsedPage(BaseModel):
    """Structured content of a single PDF page."""

    page_number: int  # 1-indexed
    text: str
    headings: list[str] = Field(default_factory=list)
    section: str = "General"
    blocks: list[ParsedBlock] = Field(default_factory=list)
    char_count: int = 0
    token_estimate: int = 0


class ChunkMetadata(BaseModel):
    """Metadata attached to every vector chunk stored in FAISS."""

    chunk_id: str
    doc_id: str
    source_file: str
    page_number: int
    section: str = "General"
    chunk_index: int
    token_count: int
    chunk_size_config: int
    overlap_pct_config: int
    char_start: int = 0
    char_end: int = 0


class DocumentInfo(BaseModel):
    """Summary of an ingested and indexed PDF document."""

    doc_id: str
    filename: str
    file_path: str
    page_count: int
    chunk_count: int
    chunk_size: int
    overlap_pct: int
    embedding_provider: str
    embedding_model: str
    indexed_at: str = Field(default_factory=_utc_now_iso)
    sections: list[str] = Field(default_factory=list)
    sample_questions: list[str] = Field(default_factory=list)
    total_tokens: int = 0


class RetrievedChunk(BaseModel):
    """A single chunk returned by FAISS similarity search."""

    chunk_id: str
    text: str
    page_number: int
    section: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    passed_threshold: bool = True
    token_count: int = 0
    rank: int = 1
    source_file: str = ""


class RAGResponse(BaseModel):
    """Complete grounded RAG answer with inline citations and source chunks."""

    question: str
    answer: str
    refused: bool
    refusal_reason: str | None = None
    cited_pages: list[int] = Field(default_factory=list)
    top_similarity: float = 0.0
    similarity_threshold: float = 0.35
    faithfulness_score: float = 1.0
    sources: list[RetrievedChunk] = Field(default_factory=list)
    generation_mode: str = "local_extractive"
    latency_ms: float = 0.0
    doc_id: str = ""
    chunk_size: int = 512
    overlap_pct: int = 10


class ChunkingExperimentConfig(BaseModel):
    """One cell in the Chunking Lab grid (256/512/1024 tokens x 0-20% overlap)."""

    chunk_size: int = Field(ge=64, le=4096)
    overlap_pct: int = Field(ge=0, le=50)

    @property
    def label(self) -> str:
        return f"{self.chunk_size}t / {self.overlap_pct}% overlap"

    @property
    def overlap_tokens(self) -> int:
        return int(round(self.chunk_size * (self.overlap_pct / 100.0)))


class ChunkingLabQuestionRun(BaseModel):
    """Per-question result for a single chunking configuration."""

    question: str
    answer: str
    refused: bool
    cited_pages: list[int]
    top_similarity: float
    avg_similarity: float
    latency_ms: float
    top_chunk_preview: str
    sources: list[RetrievedChunk] = Field(default_factory=list)


class ChunkingLabConfigSummary(BaseModel):
    """Aggregated performance of one chunking config across test questions."""

    config: ChunkingExperimentConfig
    label: str
    total_chunks: int
    avg_chunk_tokens: float
    indexing_time_ms: float
    avg_top_similarity: float
    avg_query_latency_ms: float
    citation_rate: float
    refusal_rate: float
    question_runs: list[ChunkingLabQuestionRun] = Field(default_factory=list)


class ChunkingLabResult(BaseModel):
    """Full comparison across multiple chunking configurations."""

    doc_id: str
    filename: str
    questions: list[str]
    similarity_threshold: float
    top_k: int
    results: list[ChunkingLabConfigSummary]
    recommended_config: str
    recommendation_rationale: str
    created_at: str = Field(default_factory=_utc_now_iso)


class EvalQuestion(BaseModel):
    """One question in the 20-question gold evaluation set."""

    id: str
    question: str
    category: str
    in_scope: bool
    expected_pages: list[int] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    reference_answer: str


class EvalQuestionResult(BaseModel):
    """Scored outcome for a single gold-set question."""

    question_id: str
    question: str
    category: str
    in_scope: bool
    expected_pages: list[int]
    answer: str
    refused: bool
    cited_pages: list[int]
    top_similarity: float
    has_inline_citation: bool
    page_hit: bool
    refusal_correct: bool
    keyword_recall: float
    context_faithfulness: float
    overall_score: float
    sources_preview: list[dict[str, Any]] = Field(default_factory=list)


class EvalConfigReport(BaseModel):
    """Evaluation summary for one chunking configuration on the 20-question gold set."""

    config: ChunkingExperimentConfig
    label: str
    total_chunks: int
    indexing_time_ms: float
    in_scope_count: int
    out_of_scope_count: int
    citation_compliance_rate: float  # % of answered questions with valid inline [Page N]
    page_accuracy_rate: float  # % of in-scope questions hitting expected page
    refusal_accuracy_rate: float  # % of out-of-scope questions properly refused
    false_refusal_rate: float  # % of in-scope questions wrongly refused
    avg_keyword_recall: float
    avg_faithfulness_score: float
    composite_score: float
    question_results: list[EvalQuestionResult] = Field(default_factory=list)


class EvalSummaryReport(BaseModel):
    """Complete 20-question gold set evaluation report across chunking configs."""

    doc_id: str
    filename: str
    total_questions: int
    similarity_threshold: float
    top_k: int
    embedding_model: str
    generation_mode: str
    best_config_label: str
    best_config: ChunkingExperimentConfig
    evidence_summary: str
    config_reports: list[EvalConfigReport]
    created_at: str = Field(default_factory=_utc_now_iso)
