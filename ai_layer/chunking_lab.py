"""Chunking Lab: compare 256 / 512 / 1024 tokens and 0-20% overlap on the same questions."""

from __future__ import annotations

import time
from typing import Literal

from .chunker import StructureAwareChunker
from .config import RAGConfig, get_config
from .embeddings import CachedBatchEmbeddings, get_embeddings
from .models import (
    ChunkingExperimentConfig,
    ChunkingLabConfigSummary,
    ChunkingLabQuestionRun,
    ChunkingLabResult,
    ParsedPage,
)
from .rag_pipeline import RAGPipeline
from .vector_store import FAISSVectorIndex


class ChunkingLab:
    """Runs controlled retrieval & generation comparisons across chunk sizes and overlaps."""

    def __init__(self, pipeline: RAGPipeline | None = None, config: RAGConfig | None = None) -> None:
        self.config = config or get_config()
        self.pipeline = pipeline or RAGPipeline(config=self.config)

    def run_comparison(
        self,
        doc_id: str,
        filename: str,
        pages: list[ParsedPage],
        questions: list[str],
        chunk_sizes: list[int] | None = None,
        overlap_pcts: list[int] | None = None,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
    ) -> ChunkingLabResult:
        """Benchmark every (chunk_size, overlap_pct) combination on the exact same questions."""
        sizes = chunk_sizes or self.config.lab_chunk_sizes
        overlaps = overlap_pcts if overlap_pcts is not None else self.config.lab_overlap_pcts
        clean_questions = [q.strip() for q in questions if q.strip()]
        if not clean_questions:
            raise ValueError("Chunking Lab requires at least one non-empty question.")

        base_embeddings, _, _ = get_embeddings(
            provider=embedding_provider,
            openai_api_key=openai_api_key,
            config=self.config,
        )
        embeddings = CachedBatchEmbeddings(base_embeddings)

        # Pre-chunk all configs and batch-embed all unique chunks + questions ONCE
        chunked_configs: list[tuple[ChunkingExperimentConfig, list]] = []
        all_texts: list[str] = list(clean_questions)
        for size in sizes:
            for overlap in overlaps:
                exp_cfg = ChunkingExperimentConfig(chunk_size=size, overlap_pct=overlap)
                chunker = StructureAwareChunker(chunk_size=size, overlap_pct=overlap)
                docs = chunker.chunk_pages(
                    pages=pages,
                    doc_id=f"{doc_id}_{size}_{overlap}",
                    source_file=filename,
                )
                chunked_configs.append((exp_cfg, docs))
                all_texts.extend(d.page_content for d in docs)

        embeddings.precompute(all_texts)

        summaries: list[ChunkingLabConfigSummary] = []

        for exp_cfg, docs in chunked_configs:
            t_idx = time.perf_counter()
            vstore = FAISSVectorIndex.from_documents(docs, embeddings=embeddings)
            indexing_ms = round((time.perf_counter() - t_idx) * 1000.0, 2)

            avg_tokens = (
                sum(int(d.metadata.get("token_count", 0)) for d in docs) / max(1, len(docs))
            )

            q_runs: list[ChunkingLabQuestionRun] = []
            for q in clean_questions:
                resp = self.pipeline.query(
                    question=q,
                    vector_index=vstore,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    llm_provider=llm_provider,
                    openai_api_key=openai_api_key,
                )
                avg_sim = (
                    sum(s.similarity_score for s in resp.sources) / max(1, len(resp.sources))
                )
                preview = resp.sources[0].text[:240] if resp.sources else ""
                q_runs.append(
                    ChunkingLabQuestionRun(
                        question=q,
                        answer=resp.answer,
                        refused=resp.refused,
                        cited_pages=resp.cited_pages,
                        top_similarity=resp.top_similarity,
                        avg_similarity=round(avg_sim, 4),
                        latency_ms=resp.latency_ms,
                        top_chunk_preview=preview,
                        sources=resp.sources,
                    )
                )

            answered_runs = [r for r in q_runs if not r.refused]
            citation_rate = (
                sum(1 for r in answered_runs if len(r.cited_pages) > 0)
                / max(1, len(answered_runs))
                if answered_runs
                else 0.0
            )
            refusal_rate = sum(1 for r in q_runs if r.refused) / len(q_runs)
            avg_top_sim = sum(r.top_similarity for r in q_runs) / len(q_runs)
            avg_lat = sum(r.latency_ms for r in q_runs) / len(q_runs)

            summaries.append(
                ChunkingLabConfigSummary(
                    config=exp_cfg,
                    label=exp_cfg.label,
                    total_chunks=len(docs),
                    avg_chunk_tokens=round(avg_tokens, 1),
                    indexing_time_ms=indexing_ms,
                    avg_top_similarity=round(avg_top_sim, 4),
                    avg_query_latency_ms=round(avg_lat, 2),
                    citation_rate=round(citation_rate, 4),
                    refusal_rate=round(refusal_rate, 4),
                    question_runs=q_runs,
                )
            )

        # Rank configs by semantic retrieval quality, citation coverage, and non-trivial context balance
        def _rank_key(item: ChunkingLabConfigSummary) -> float:
            # Prefer high top similarity and citation rate, with mild latency penalty
            return (item.avg_top_similarity * 0.70) + (item.citation_rate * 0.25) - (
                min(item.avg_query_latency_ms, 2000.0) / 40000.0
            )

        best = max(summaries, key=_rank_key)
        rationale = (
            f"Recommended '{best.label}' with highest average top-1 cosine similarity "
            f"({best.avg_top_similarity:.3f}), {best.citation_rate * 100:.0f}% citation compliance, "
            f"{best.total_chunks} chunks (avg {best.avg_chunk_tokens:.0f} tokens/chunk), "
            f"and {best.avg_query_latency_ms:.1f} ms average query latency."
        )

        return ChunkingLabResult(
            doc_id=doc_id,
            filename=filename,
            questions=clean_questions,
            similarity_threshold=similarity_threshold,
            top_k=top_k,
            results=summaries,
            recommended_config=best.label,
            recommendation_rationale=rationale,
        )
