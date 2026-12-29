"""Grounded RAG Q&A endpoint with inline page citations and similarity-threshold refusal."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas import QueryRequest, RAGResponse
from backend.service import get_document_service

router = APIRouter(prefix="/api/query", tags=["RAG Query"])


@router.post("", response_model=RAGResponse)
def ask_question(request: QueryRequest) -> RAGResponse:
    service = get_document_service()
    try:
        return service.query_document(
            doc_id=request.doc_id,
            question=request.question,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            llm_provider=request.llm_provider,
            openai_api_key=request.openai_api_key or None,
            openai_model=request.openai_model or None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc
