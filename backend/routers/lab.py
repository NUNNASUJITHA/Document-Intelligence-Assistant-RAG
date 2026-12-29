"""Chunking Lab endpoint comparing 256 / 512 / 1024 tokens x 0-20% overlap."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas import ChunkingLabRequest, ChunkingLabResult
from backend.service import get_document_service

router = APIRouter(prefix="/api/lab", tags=["Chunking Lab"])


@router.post("/compare", response_model=ChunkingLabResult)
def run_chunking_lab(request: ChunkingLabRequest) -> ChunkingLabResult:
    service = get_document_service()
    try:
        return service.run_chunking_lab(
            doc_id=request.doc_id,
            questions=request.questions,
            chunk_sizes=request.chunk_sizes,
            overlap_pcts=request.overlap_pcts,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            embedding_provider=request.embedding_provider,
            llm_provider=request.llm_provider,
            openai_api_key=request.openai_api_key or None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chunking Lab failed: {exc}") from exc
