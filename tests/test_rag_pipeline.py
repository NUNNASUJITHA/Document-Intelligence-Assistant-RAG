"""End-to-end automated tests for AI Layer + FastAPI Backend Layer."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ai_layer.chunker import StructureAwareChunker
from ai_layer.evaluator import compute_context_faithfulness
from ai_layer.parser import PDFParser
from ai_layer.rag_pipeline import RAGPipeline
from backend.main import create_app

SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_docs" / "ApexCloud_Enterprise_Handbook_2026.pdf"


@pytest.fixture(scope="module")
def sample_pdf() -> Path:
    assert SAMPLE_PDF.exists(), f"Sample PDF missing at {SAMPLE_PDF}"
    return SAMPLE_PDF


@pytest.fixture(scope="module")
def pipeline() -> RAGPipeline:
    return RAGPipeline()


@pytest.fixture(scope="module")
def indexed_sample(pipeline: RAGPipeline, sample_pdf: Path):
    return pipeline.ingest_pdf(
        file_path=sample_pdf,
        chunk_size=512,
        overlap_pct=10,
        persist=False,
    )


def test_pymupdf_parser_extracts_all_12_pages_and_headings(sample_pdf: Path) -> None:
    parser = PDFParser()
    pages = parser.parse_pdf(sample_pdf)
    assert len(pages) == 12
    assert pages[0].page_number == 1
    assert pages[11].page_number == 12
    assert any("Paid Time Off" in h or "PTO" in h for h in pages[1].headings)
    assert all(len(p.text) > 100 for p in pages)


def test_structure_aware_chunker_sizes_and_overlaps(sample_pdf: Path) -> None:
    pages = PDFParser().parse_pdf(sample_pdf)
    c256_0 = StructureAwareChunker(chunk_size=256, overlap_pct=0).chunk_pages(pages, "d1", "s.pdf")
    c256_20 = StructureAwareChunker(chunk_size=256, overlap_pct=20).chunk_pages(pages, "d1", "s.pdf")
    c512_10 = StructureAwareChunker(chunk_size=512, overlap_pct=10).chunk_pages(pages, "d1", "s.pdf")
    c1024_10 = StructureAwareChunker(chunk_size=1024, overlap_pct=10).chunk_pages(pages, "d1", "s.pdf")

    assert len(c256_0) > len(c512_10) >= len(c1024_10)
    assert len(c256_20) >= len(c256_0)
    # Every chunk retains exact page metadata
    assert all(1 <= d.metadata["page_number"] <= 12 for d in c512_10)


def test_in_scope_question_cites_correct_page_and_is_faithful(
    pipeline: RAGPipeline, indexed_sample
) -> None:
    doc_info, vstore, _, _ = indexed_sample
    resp = pipeline.query(
        question="What is the annual in-network deductible for the Gold PPO medical insurance plan?",
        vector_index=vstore,
        doc_info=doc_info,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert not resp.refused
    assert 4 in resp.cited_pages
    assert re.search(r"\[Page\s+4\]", resp.answer)
    assert "$500" in resp.answer
    assert len(resp.sources) == 4
    faithfulness = compute_context_faithfulness(
        resp.answer, [s.text for s in resp.sources if s.passed_threshold], resp.refused
    )
    assert faithfulness >= 0.90


def test_out_of_scope_question_triggers_refusal(pipeline: RAGPipeline, indexed_sample) -> None:
    doc_info, vstore, _, _ = indexed_sample
    resp = pipeline.query(
        question="What is the recipe and oven baking temperature for making traditional sourdough bread?",
        vector_index=vstore,
        doc_info=doc_info,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert resp.refused is True
    assert "I don't know" in resp.answer
    assert resp.cited_pages == []
    assert resp.top_similarity < 0.35


def test_explicit_page_number_lookup_and_invalid_page_refusal(
    pipeline: RAGPipeline, indexed_sample
) -> None:
    doc_info, vstore, _, _ = indexed_sample
    resp_p4 = pipeline.query(
        question="what is in page number 4",
        vector_index=vstore,
        doc_info=doc_info,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert resp_p4.refused is False
    assert resp_p4.cited_pages == [4]
    assert all(s.page_number == 4 for s in resp_p4.sources)
    assert "Meridian Health Shield" in resp_p4.answer or "Gold PPO" in resp_p4.answer or "deductible" in resp_p4.answer

    resp_p99 = pipeline.query(
        question="what is in page number 99",
        vector_index=vstore,
        doc_info=doc_info,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert resp_p99.refused is True
    assert "I don't know" in resp_p99.answer


def test_exact_code_identifier_hybrid_retrieval(pipeline: RAGPipeline) -> None:
    audit_pdf = PROJECT_ROOT / "data" / "sample_docs" / "StrideOps_Q4_Security_Audit_Report_2026.pdf"
    if not audit_pdf.exists():
        pytest.skip("Audit sample PDF not generated.")
    doc_info, vstore, _, _ = pipeline.ingest_pdf(
        file_path=audit_pdf, chunk_size=256, overlap_pct=10, persist=False
    )
    resp = pipeline.query(
        question="What was FINDING-H01 and when was it remediated?",
        vector_index=vstore,
        doc_info=doc_info,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert resp.refused is False
    assert 2 in resp.cited_pages
    assert "August 19, 2026" in resp.answer or "Broken Object Level Authorization" in resp.answer

    # Out-of-scope question on the audit PDF still cleanly refuses
    oos = pipeline.query(
        question="What is the hotel nightly rate cap in New York?",
        vector_index=vstore,
        doc_info=doc_info,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert oos.refused is True


def test_fastapi_backend_end_to_end(sample_pdf: Path) -> None:
    app = create_app()
    client = TestClient(app)

    # 1. Health check
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # 2. Upload PDF at runtime
    with sample_pdf.open("rb") as f:
        r_up = client.post(
            "/api/documents/upload",
            files={"file": (sample_pdf.name, f, "application/pdf")},
            data={"chunk_size": "512", "overlap_pct": "10"},
        )
    assert r_up.status_code == 200
    doc_id = r_up.json()["doc_id"]
    assert r_up.json()["page_count"] == 12

    # 3. Query in-scope
    r_q = client.post(
        "/api/query",
        json={
            "doc_id": doc_id,
            "question": "How many weeks of paid parental leave does ApexCloud provide?",
            "top_k": 4,
            "similarity_threshold": 0.35,
        },
    )
    assert r_q.status_code == 200
    body = r_q.json()
    assert body["refused"] is False
    assert 2 in body["cited_pages"]
    assert "16 weeks" in body["answer"]

    # 4. Query out-of-scope -> refusal
    r_oos = client.post(
        "/api/query",
        json={
            "doc_id": doc_id,
            "question": "What was the winning team of the 2026 FIFA World Cup?",
            "top_k": 4,
            "similarity_threshold": 0.35,
        },
    )
    assert r_oos.status_code == 200
    assert r_oos.json()["refused"] is True
    assert "I don't know" in r_oos.json()["answer"]

    # 5. Chunking Lab compare
    r_lab = client.post(
        "/api/lab/compare",
        json={
            "doc_id": doc_id,
            "questions": ["What is the annual tuition reimbursement cap?"],
            "chunk_sizes": [256, 512],
            "overlap_pcts": [0, 20],
            "top_k": 3,
            "similarity_threshold": 0.35,
        },
    )
    assert r_lab.status_code == 200
    lab_body = r_lab.json()
    assert len(lab_body["results"]) == 4
    assert lab_body["recommended_config"]

    # 6. Gold set endpoint
    r_gold = client.get("/api/evaluation/gold-set")
    assert r_gold.status_code == 200
    assert r_gold.json()["total"] == 20
