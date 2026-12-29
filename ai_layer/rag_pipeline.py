"""End-to-end RAG Pipeline orchestrating PyMuPDF -> Chunking -> Embeddings -> FAISS -> Grounded Q&A."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document

from .chunker import StructureAwareChunker
from .config import RAGConfig, get_config
from .embeddings import get_embeddings
from .generator import STOPWORDS, GroundedGenerator
from .models import DocumentInfo, ParsedPage, RAGResponse
from .parser import PDFParser
from .vector_store import FAISSVectorIndex


def _score_live_faithfulness(answer: str, retrieved_texts: list[str], refused: bool) -> float:
    """Compute live grounding faithfulness (0.0 to 1.0) of an answer against its retrieved chunks."""
    if refused:
        return 1.0
    cleaned = re.sub(r"\[Page\s+\d+\]", "", answer, flags=re.IGNORECASE).strip()
    if not cleaned or not retrieved_texts:
        return 0.0
    ctx = " ".join(retrieved_texts)
    ans_tokens = {
        t for t in re.findall(r"[a-z0-9%$]+", cleaned.lower()) if len(t) > 1 and t not in STOPWORDS
    }
    ctx_tokens = {
        t for t in re.findall(r"[a-z0-9%$]+", ctx.lower()) if len(t) > 1 and t not in STOPWORDS
    }
    if not ans_tokens:
        return 0.0
    token_support = len(ans_tokens & ctx_tokens) / len(ans_tokens)
    ans_nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?", cleaned))
    ctx_nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?", ctx))
    if ans_nums:
        num_support = len(ans_nums & ctx_nums) / len(ans_nums)
        return round(0.65 * token_support + 0.35 * num_support, 4)
    return round(token_support, 4)


class RAGPipeline:
    """Core AI Layer pipeline for Document Intelligence Assistant."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or get_config()
        self.parser = PDFParser()
        self.generator = GroundedGenerator(config=self.config)

    @staticmethod
    def compute_doc_id(file_path: str | Path, chunk_size: int, overlap_pct: int) -> str:
        """Stable short identifier derived from file content hash + chunk config."""
        path = Path(file_path)
        hasher = hashlib.sha256()
        hasher.update(path.read_bytes())
        hasher.update(f":{chunk_size}:{overlap_pct}".encode("utf-8"))
        return hasher.hexdigest()[:12]

    def parse(self, file_path: str | Path) -> list[ParsedPage]:
        return self.parser.parse_pdf(file_path)

    def chunk(
        self,
        pages: list[ParsedPage],
        doc_id: str,
        source_file: str,
        chunk_size: int | None = None,
        overlap_pct: int | None = None,
    ) -> list[Document]:
        size = chunk_size if chunk_size is not None else self.config.default_chunk_size
        overlap = overlap_pct if overlap_pct is not None else self.config.default_overlap_pct
        chunker = StructureAwareChunker(chunk_size=size, overlap_pct=overlap)
        return chunker.chunk_pages(pages=pages, doc_id=doc_id, source_file=source_file)

    def ingest_pdf(
        self,
        file_path: str | Path,
        filename: str | None = None,
        chunk_size: int | None = None,
        overlap_pct: int | None = None,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        openai_api_key: str | None = None,
        persist: bool = True,
    ) -> tuple[DocumentInfo, FAISSVectorIndex, list[ParsedPage], list[Document]]:
        """Full ingestion pipeline: parse -> chunk -> embed -> FAISS vector index."""
        path = Path(file_path)
        display_name = filename or path.name
        size = chunk_size if chunk_size is not None else self.config.default_chunk_size
        overlap = overlap_pct if overlap_pct is not None else self.config.default_overlap_pct

        doc_id = self.compute_doc_id(path, chunk_size=size, overlap_pct=overlap)
        pages = self.parse(path)
        chunks = self.chunk(
            pages=pages,
            doc_id=doc_id,
            source_file=display_name,
            chunk_size=size,
            overlap_pct=overlap,
        )

        embeddings, resolved_provider, resolved_model = get_embeddings(
            provider=embedding_provider,
            openai_api_key=openai_api_key,
            config=self.config,
        )
        vector_index = FAISSVectorIndex.from_documents(chunks, embeddings=embeddings)

        if persist:
            index_dir = self.config.indexes_dir / doc_id
            vector_index.save(index_dir)

        sections: list[str] = []
        for p in pages:
            for h in p.headings:
                if h not in sections:
                    sections.append(h)

        sample_questions = self._generate_sample_questions(pages=pages, sections=sections)
        total_tokens = sum(int(c.metadata.get("token_count", 0)) for c in chunks)

        doc_info = DocumentInfo(
            doc_id=doc_id,
            filename=display_name,
            file_path=str(path),
            page_count=len(pages),
            chunk_count=len(chunks),
            chunk_size=size,
            overlap_pct=overlap,
            embedding_provider=resolved_provider,
            embedding_model=resolved_model,
            sections=sections,
            sample_questions=sample_questions,
            total_tokens=total_tokens,
        )
        return doc_info, vector_index, pages, chunks

    @staticmethod
    def _generate_sample_questions(
        pages: list[ParsedPage], sections: list[str]
    ) -> list[str]:
        """Auto-generate 3 tailored in-scope sample questions from any uploaded PDF's structure."""
        # Clean and prioritize meaningful headings (skip document title/person name on very top if others exist)
        cleaned_headings: list[str] = []
        for raw_h in sections:
            h = re.sub(r"^\d+(\.\d+)*\.?\s*", "", raw_h).strip()
            if len(h) < 4 or len(h) > 90:
                continue
            # Skip generic boilerplate or 1-word table column headers (e.g. "Date", "Day", "No")
            if h.lower() in {
                "introduction", "table of contents", "contents", "index", "appendix",
                "date", "day", "days", "no", "s.no", "sl.no", "sr.no", "name", "type",
                "status", "remarks", "notes", "note", "total", "amount", "description",
                "location", "category", "item", "value", "page",
            }:
                continue
            if h not in cleaned_headings:
                cleaned_headings.append(h)

        # If first heading looks like a person's name (2 ALL-CAPS words on Page 1 with >3 other headings), skip it
        if (
            len(cleaned_headings) >= 4
            and len(cleaned_headings[0].split()) <= 3
            and cleaned_headings[0].isupper()
            and not any(
                k in cleaned_headings[0].lower()
                for k in ("summary", "overview", "policy", "objective", "skills", "experience", "education", "projects")
            )
        ):
            cleaned_headings = cleaned_headings[1:]

        # Pick up to 3 well-spaced headings across the document for diverse coverage
        chosen: list[str] = []
        if len(cleaned_headings) <= 3:
            chosen = cleaned_headings
        else:
            step = max(1, len(cleaned_headings) // 3)
            for idx in (0, step, min(len(cleaned_headings) - 1, step * 2)):
                if cleaned_headings[idx] not in chosen:
                    chosen.append(cleaned_headings[idx])
            for h in cleaned_headings:
                if len(chosen) >= 3:
                    break
                if h not in chosen:
                    chosen.append(h)

        questions: list[str] = []
        templates = [
            "What are the key details under {topic}?",
            "What does this document say about {topic}?",
            "Summarize the main points in {topic}.",
        ]
        for idx, heading in enumerate(chosen[:3]):
            # Short 1-2 word ALL-CAPS headings (e.g. EXPERIENCE, PROJECTS, TECHNICAL SKILLS)
            # look crispest in title case
            display_topic = heading.title() if heading.isupper() else heading
            # Keep short direct questions for 1-2 word resume-like sections so section matching hits 100%
            if len(heading.split()) <= 2 and heading.isupper():
                questions.append(f"What are the details in {display_topic}?")
            else:
                questions.append(templates[idx % len(templates)].format(topic=display_topic))

        # Fallback if PDF had fewer than 3 headings: use page-level prompts
        page_idx = 1
        while len(questions) < 3 and page_idx <= len(pages):
            q = f"What is covered on page {page_idx}?"
            if q not in questions:
                questions.append(q)
            page_idx += 1

        return questions[:3]

    def query(
        self,
        question: str,
        vector_index: FAISSVectorIndex,
        doc_info: DocumentInfo | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
        openai_model: str | None = None,
    ) -> RAGResponse:
        """Retrieve top-k chunks, enforce similarity threshold refusal, and generate cited answer."""
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.config.default_top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.config.default_similarity_threshold
        )

        retrieved = vector_index.search(
            query=question,
            top_k=k,
            similarity_threshold=threshold,
        )
        top_sim = retrieved[0].similarity_score if retrieved else 0.0
        qualifying = [c for c in retrieved if c.passed_threshold]

        # Refusal behavior when retrieval is weak (below similarity threshold)
        if not qualifying:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            reason = (
                f"Top chunk similarity ({top_sim:.3f}) fell below the configured "
                f"threshold ({threshold:.2f}). Refusing instead of guessing."
            )
            return RAGResponse(
                question=question,
                answer=self.config.refusal_message,
                refused=True,
                refusal_reason=reason,
                cited_pages=[],
                top_similarity=top_sim,
                similarity_threshold=threshold,
                sources=retrieved,
                generation_mode="threshold_refusal",
                latency_ms=elapsed_ms,
                doc_id=doc_info.doc_id if doc_info else "",
                chunk_size=doc_info.chunk_size if doc_info else self.config.default_chunk_size,
                overlap_pct=doc_info.overlap_pct if doc_info else self.config.default_overlap_pct,
            )

        answer, cited_pages, model_refused, gen_mode = self.generator.generate(
            question=question,
            chunks=qualifying,
            llm_provider=llm_provider,
            openai_api_key=openai_api_key,
            openai_model=openai_model,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        live_faithfulness = _score_live_faithfulness(
            answer=answer,
            retrieved_texts=[c.text for c in qualifying],
            refused=model_refused,
        )

        return RAGResponse(
            question=question,
            answer=answer,
            refused=model_refused,
            refusal_reason="Model determined context did not support an answer."
            if model_refused
            else None,
            cited_pages=cited_pages,
            top_similarity=top_sim,
            similarity_threshold=threshold,
            faithfulness_score=live_faithfulness,
            sources=retrieved,
            generation_mode=gen_mode,
            latency_ms=elapsed_ms,
            doc_id=doc_info.doc_id if doc_info else "",
            chunk_size=doc_info.chunk_size if doc_info else self.config.default_chunk_size,
            overlap_pct=doc_info.overlap_pct if doc_info else self.config.default_overlap_pct,
        )
