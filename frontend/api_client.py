"""HTTP client connecting the Streamlit frontend layer to the FastAPI backend layer."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


class BackendAPIClient:
    """Thin typed HTTP client with persistent keep-alive pooling for the FastAPI backend."""

    def __init__(self, base_url: str = DEFAULT_BACKEND_URL, timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )

    def _handle(self, resp: httpx.Response) -> dict[str, Any]:
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"Backend error ({resp.status_code}): {detail}")
        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._handle(self._client.get("/health", timeout=5.0))

    def list_documents(self) -> list[dict[str, Any]]:
        data = self._handle(self._client.get("/api/documents", timeout=10.0))
        return data.get("documents", [])

    def upload_pdf(
        self,
        filename: str,
        file_bytes: bytes,
        chunk_size: int,
        overlap_pct: int,
        embedding_provider: str | None = None,
        openai_api_key: str | None = None,
    ) -> dict[str, Any]:
        form_data: dict[str, Any] = {
            "chunk_size": str(chunk_size),
            "overlap_pct": str(overlap_pct),
        }
        if embedding_provider:
            form_data["embedding_provider"] = embedding_provider
        if openai_api_key:
            form_data["openai_api_key"] = openai_api_key

        files = {"file": (filename, file_bytes, "application/pdf")}
        return self._handle(
            self._client.post("/api/documents/upload", data=form_data, files=files, timeout=self.timeout)
        )

    def load_sample_pdf(
        self,
        chunk_size: int = 512,
        overlap_pct: int = 10,
        embedding_provider: str | None = None,
        openai_api_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chunk_size": chunk_size,
            "overlap_pct": overlap_pct,
            "embedding_provider": embedding_provider,
            "openai_api_key": openai_api_key or None,
        }
        return self._handle(
            self._client.post("/api/documents/load-sample", json=payload, timeout=self.timeout)
        )

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        return self._handle(self._client.delete(f"/api/documents/{doc_id}", timeout=10.0))

    def query(
        self,
        doc_id: str,
        question: str,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        llm_provider: str | None = None,
        openai_api_key: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "doc_id": doc_id,
            "question": question,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "llm_provider": llm_provider,
            "openai_api_key": openai_api_key or None,
        }
        return self._handle(self._client.post("/api/query", json=payload, timeout=self.timeout))

    def run_chunking_lab(
        self,
        doc_id: str,
        questions: list[str],
        chunk_sizes: list[int],
        overlap_pcts: list[int],
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        embedding_provider: str | None = None,
        llm_provider: str | None = None,
        openai_api_key: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "doc_id": doc_id,
            "questions": questions,
            "chunk_sizes": chunk_sizes,
            "overlap_pcts": overlap_pcts,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "embedding_provider": embedding_provider,
            "llm_provider": llm_provider,
            "openai_api_key": openai_api_key or None,
        }
        return self._handle(self._client.post("/api/lab/compare", json=payload, timeout=300.0))

    def get_gold_set(self) -> dict[str, Any]:
        return self._handle(self._client.get("/api/evaluation/gold-set", timeout=10.0))

    def run_evaluation(
        self,
        doc_id: str | None = None,
        chunk_sizes: list[int] | None = None,
        overlap_pcts: list[int] | None = None,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        embedding_provider: str | None = None,
        llm_provider: str | None = None,
        openai_api_key: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "doc_id": doc_id,
            "chunk_sizes": chunk_sizes or [256, 512, 1024],
            "overlap_pcts": overlap_pcts if overlap_pcts is not None else [0, 10, 20],
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "embedding_provider": embedding_provider,
            "llm_provider": llm_provider,
            "openai_api_key": openai_api_key or None,
        }
        return self._handle(self._client.post("/api/evaluation/run", json=payload, timeout=360.0))

    def get_latest_evaluation(self) -> dict[str, Any] | None:
        resp = self._client.get("/api/evaluation/latest", timeout=10.0)
        if resp.status_code == 404:
            return None
        return self._handle(resp)
