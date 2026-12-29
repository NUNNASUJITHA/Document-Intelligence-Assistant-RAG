"""Backend service layer managing document registry, FAISS indexes, labs, and evaluations."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document

from ai_layer.chunking_lab import ChunkingLab
from ai_layer.config import RAGConfig, get_config
from ai_layer.embeddings import get_embeddings
from ai_layer.evaluator import GoldSetEvaluator
from ai_layer.models import (
    ChunkingLabResult,
    DocumentInfo,
    EvalQuestion,
    EvalSummaryReport,
    ParsedPage,
    RAGResponse,
)
from ai_layer.rag_pipeline import RAGPipeline
from ai_layer.vector_store import FAISSVectorIndex


class DocumentService:
    """Stateful service bridging FastAPI endpoints and the AI Layer."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or get_config()
        self.config.ensure_directories()
        self.pipeline = RAGPipeline(config=self.config)
        self.chunking_lab = ChunkingLab(pipeline=self.pipeline, config=self.config)
        self.evaluator = GoldSetEvaluator(pipeline=self.pipeline, config=self.config)

        self._registry_path = self.config.indexes_dir / "registry.json"
        self._documents: dict[str, DocumentInfo] = {}
        self._indexes: dict[str, FAISSVectorIndex] = {}
        self._pages_cache: dict[str, list[ParsedPage]] = {}
        self._chunks_cache: dict[str, list[Document]] = {}

        self._load_registry()

    def _load_registry(self) -> None:
        if not self._registry_path.exists():
            return
        try:
            raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
            for doc_id, data in raw.items():
                info = DocumentInfo(**data)
                if Path(info.file_path).exists():
                    if not info.sample_questions and info.sections:
                        info.sample_questions = self.pipeline._generate_sample_questions(
                            pages=[], sections=info.sections
                        )
                    self._documents[doc_id] = info
        except Exception:
            self._documents = {}

    def _save_registry(self) -> None:
        payload = {doc_id: info.model_dump() for doc_id, info in self._documents.items()}
        self._registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_documents(self) -> list[DocumentInfo]:
        return sorted(
            self._documents.values(),
            key=lambda d: d.indexed_at,
            reverse=True,
        )

    def get_document_info(self, doc_id: str) -> DocumentInfo:
        if doc_id not in self._documents:
            raise KeyError(f"Document '{doc_id}' not found.")
        return self._documents[doc_id]

    def ingest_uploaded_bytes(
        self,
        filename: str,
        content: bytes,
        chunk_size: int = 512,
        overlap_pct: int = 10,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        openai_api_key: str | None = None,
    ) -> DocumentInfo:
        safe_name = Path(filename).name
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError("Only PDF files (.pdf) are supported.")
        if not content:
            raise ValueError("Uploaded PDF file is empty.")

        dest_path = self.config.uploads_dir / safe_name
        dest_path.write_bytes(content)
        return self.ingest_file(
            file_path=dest_path,
            filename=safe_name,
            chunk_size=chunk_size,
            overlap_pct=overlap_pct,
            embedding_provider=embedding_provider,
            openai_api_key=openai_api_key,
        )

    def ingest_file(
        self,
        file_path: str | Path,
        filename: str | None = None,
        chunk_size: int = 512,
        overlap_pct: int = 10,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        openai_api_key: str | None = None,
    ) -> DocumentInfo:
        doc_info, vector_index, pages, chunks = self.pipeline.ingest_pdf(
            file_path=file_path,
            filename=filename,
            chunk_size=chunk_size,
            overlap_pct=overlap_pct,
            embedding_provider=embedding_provider,
            openai_api_key=openai_api_key,
            persist=True,
        )
        self._documents[doc_info.doc_id] = doc_info
        self._indexes[doc_info.doc_id] = vector_index
        self._pages_cache[doc_info.doc_id] = pages
        self._chunks_cache[doc_info.doc_id] = chunks
        self._save_registry()
        return doc_info

    def get_sample_pdf_path(self) -> Path:
        sample_path = self.config.sample_docs_dir / "ApexCloud_Enterprise_Handbook_2026.pdf"
        if not sample_path.exists():
            raise FileNotFoundError(
                f"Sample PDF not found at {sample_path}. Run scripts/generate_sample_pdf.py first."
            )
        return sample_path

    def load_sample_document(
        self,
        chunk_size: int = 512,
        overlap_pct: int = 10,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        openai_api_key: str | None = None,
    ) -> DocumentInfo:
        sample_path = self.get_sample_pdf_path()
        return self.ingest_file(
            file_path=sample_path,
            filename=sample_path.name,
            chunk_size=chunk_size,
            overlap_pct=overlap_pct,
            embedding_provider=embedding_provider,
            openai_api_key=openai_api_key,
        )

    def delete_document(self, doc_id: str) -> None:
        if doc_id not in self._documents:
            raise KeyError(f"Document '{doc_id}' not found.")
        self._documents.pop(doc_id, None)
        self._indexes.pop(doc_id, None)
        self._pages_cache.pop(doc_id, None)
        self._chunks_cache.pop(doc_id, None)
        index_dir = self.config.indexes_dir / doc_id
        if index_dir.exists():
            shutil.rmtree(index_dir, ignore_errors=True)
        self._save_registry()

    def _get_or_load_index(
        self, doc_id: str, openai_api_key: str | None = None
    ) -> FAISSVectorIndex:
        info = self.get_document_info(doc_id)
        if doc_id in self._indexes:
            return self._indexes[doc_id]

        index_dir = self.config.indexes_dir / doc_id
        embeddings, _, _ = get_embeddings(
            provider=info.embedding_provider,  # type: ignore[arg-type]
            model_name=info.embedding_model,
            openai_api_key=openai_api_key,
            config=self.config,
        )
        if index_dir.exists():
            vstore = FAISSVectorIndex.load(index_dir, embeddings=embeddings)
            self._indexes[doc_id] = vstore
            return vstore

        # Rebuild from source PDF if persisted index was deleted
        _, vstore, pages, chunks = self.pipeline.ingest_pdf(
            file_path=info.file_path,
            filename=info.filename,
            chunk_size=info.chunk_size,
            overlap_pct=info.overlap_pct,
            embedding_provider=info.embedding_provider,  # type: ignore[arg-type]
            openai_api_key=openai_api_key,
            persist=True,
        )
        self._indexes[doc_id] = vstore
        self._pages_cache[doc_id] = pages
        self._chunks_cache[doc_id] = chunks
        return vstore

    def get_pages(self, doc_id: str) -> list[ParsedPage]:
        info = self.get_document_info(doc_id)
        if doc_id not in self._pages_cache:
            self._pages_cache[doc_id] = self.pipeline.parse(info.file_path)
        return self._pages_cache[doc_id]

    def get_chunks_preview(self, doc_id: str) -> list[dict]:
        info = self.get_document_info(doc_id)
        if doc_id not in self._chunks_cache:
            pages = self.get_pages(doc_id)
            self._chunks_cache[doc_id] = self.pipeline.chunk(
                pages=pages,
                doc_id=doc_id,
                source_file=info.filename,
                chunk_size=info.chunk_size,
                overlap_pct=info.overlap_pct,
            )
        return [
            {
                "chunk_id": doc.metadata.get("chunk_id"),
                "page_number": doc.metadata.get("page_number"),
                "section": doc.metadata.get("section"),
                "token_count": doc.metadata.get("token_count"),
                "text": doc.page_content,
            }
            for doc in self._chunks_cache[doc_id]
        ]

    def query_document(
        self,
        doc_id: str,
        question: str,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
        openai_model: str | None = None,
    ) -> RAGResponse:
        info = self.get_document_info(doc_id)
        vstore = self._get_or_load_index(doc_id, openai_api_key=openai_api_key)
        return self.pipeline.query(
            question=question,
            vector_index=vstore,
            doc_info=info,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            llm_provider=llm_provider,
            openai_api_key=openai_api_key,
            openai_model=openai_model,
        )

    def run_chunking_lab(
        self,
        doc_id: str,
        questions: list[str],
        chunk_sizes: list[int],
        overlap_pcts: list[int],
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
    ) -> ChunkingLabResult:
        info = self.get_document_info(doc_id)
        pages = self.get_pages(doc_id)
        return self.chunking_lab.run_comparison(
            doc_id=doc_id,
            filename=info.filename,
            pages=pages,
            questions=questions,
            chunk_sizes=chunk_sizes,
            overlap_pcts=overlap_pcts,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
            openai_api_key=openai_api_key,
        )

    def get_gold_set(self) -> list[EvalQuestion]:
        gold_path = self.config.data_dir / "gold_set.json"
        if not gold_path.exists():
            raise FileNotFoundError(f"Gold set file not found at {gold_path}")
        return self.evaluator.load_gold_set(gold_path)

    def run_gold_evaluation(
        self,
        doc_id: str | None = None,
        chunk_sizes: list[int] | None = None,
        overlap_pcts: list[int] | None = None,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
    ) -> EvalSummaryReport:
        if doc_id is None:
            info = self.load_sample_document(
                embedding_provider=embedding_provider,
                openai_api_key=openai_api_key,
            )
            doc_id = info.doc_id
        else:
            info = self.get_document_info(doc_id)

        pages = self.get_pages(doc_id)
        # Use curated gold_set.json for the sample handbook; dynamically auto-generate
        # a live 20-question evaluation suite for any other uploaded PDF!
        if info.filename == "ApexCloud_Enterprise_Handbook_2026.pdf":
            gold_questions = self.get_gold_set()
        else:
            gold_questions = self.evaluator.generate_dynamic_gold_set(
                pages=pages,
                filename=info.filename,
            )

        return self.evaluator.evaluate(
            doc_id=doc_id,
            filename=info.filename,
            pages=pages,
            gold_questions=gold_questions,
            chunk_sizes=chunk_sizes,
            overlap_pcts=overlap_pcts,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
            openai_api_key=openai_api_key,
            save_report=(info.filename == "ApexCloud_Enterprise_Handbook_2026.pdf"),
        )

    def get_latest_evaluation_report(self) -> EvalSummaryReport | None:
        report_path = self.config.reports_dir / "latest_gold_eval.json"
        if not report_path.exists():
            return None
        return EvalSummaryReport.model_validate_json(report_path.read_text(encoding="utf-8"))


_service_singleton: DocumentService | None = None


def get_document_service() -> DocumentService:
    global _service_singleton
    if _service_singleton is None:
        _service_singleton = DocumentService()
    return _service_singleton
