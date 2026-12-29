"""20-Question Gold Set Evaluation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas import EvaluationRunRequest, EvalSummaryReport, GoldSetResponse
from backend.service import get_document_service

router = APIRouter(prefix="/api/evaluation", tags=["Gold Set Evaluation"])


@router.get("/gold-set", response_model=GoldSetResponse)
def get_gold_set() -> GoldSetResponse:
    service = get_document_service()
    try:
        questions = service.get_gold_set()
        in_scope = sum(1 for q in questions if q.in_scope)
        return GoldSetResponse(
            total=len(questions),
            in_scope_count=in_scope,
            out_of_scope_count=len(questions) - in_scope,
            questions=questions,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/run", response_model=EvalSummaryReport)
def run_evaluation(request: EvaluationRunRequest) -> EvalSummaryReport:
    service = get_document_service()
    try:
        return service.run_gold_evaluation(
            doc_id=request.doc_id,
            chunk_sizes=request.chunk_sizes,
            overlap_pcts=request.overlap_pcts,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            embedding_provider=request.embedding_provider,
            llm_provider=request.llm_provider,
            openai_api_key=request.openai_api_key or None,
        )
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc


@router.get("/latest", response_model=EvalSummaryReport)
def get_latest_report() -> EvalSummaryReport:
    service = get_document_service()
    report = service.get_latest_evaluation_report()
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="No evaluation report has been generated yet. Run POST /api/evaluation/run first.",
        )
    return report
