"""Document upload, sample loading, listing, chunk inspection, and deletion routes."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.schemas import (
    DocumentChunksResponse,
    DocumentInfo,
    DocumentListResponse,
    LoadSampleRequest,
)
from backend.service import get_document_service

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.get("", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    service = get_document_service()
    return DocumentListResponse(documents=service.list_documents())


@router.post("/upload", response_model=DocumentInfo)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=512),
    overlap_pct: int = Form(default=10),
    embedding_provider: Literal["huggingface", "openai"] | None = Form(default=None),
    openai_api_key: str | None = Form(default=None),
) -> DocumentInfo:
    service = get_document_service()
    try:
        content = await file.read()
        return service.ingest_uploaded_bytes(
            filename=file.filename or "uploaded.pdf",
            content=content,
            chunk_size=chunk_size,
            overlap_pct=overlap_pct,
            embedding_provider=embedding_provider,
            openai_api_key=openai_api_key or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {exc}") from exc


@router.post("/load-sample", response_model=DocumentInfo)
def load_sample_document(request: LoadSampleRequest) -> DocumentInfo:
    service = get_document_service()
    try:
        return service.load_sample_document(
            chunk_size=request.chunk_size,
            overlap_pct=request.overlap_pct,
            embedding_provider=request.embedding_provider,
            openai_api_key=request.openai_api_key or None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load sample PDF: {exc}") from exc


@router.get("/{doc_id}/chunks", response_model=DocumentChunksResponse)
def get_document_chunks(doc_id: str) -> DocumentChunksResponse:
    service = get_document_service()
    try:
        info = service.get_document_info(doc_id)
        chunks = service.get_chunks_preview(doc_id)
        return DocumentChunksResponse(
            doc_id=doc_id,
            filename=info.filename,
            total_chunks=len(chunks),
            chunks=chunks,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/{doc_id}")
def delete_document(doc_id: str) -> dict:
    service = get_document_service()
    try:
        service.delete_document(doc_id)
        return {"deleted": True, "doc_id": doc_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
