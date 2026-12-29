"""CLI runner for the 20-question Gold Set faithfulness benchmark across chunking configs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ai_layer.config import get_config
from ai_layer.evaluator import GoldSetEvaluator
from ai_layer.rag_pipeline import RAGPipeline

SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_docs" / "ApexCloud_Enterprise_Handbook_2026.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 20-question Gold Set Faithfulness & Chunking Benchmark."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=SAMPLE_PDF,
        help="Path to the PDF to evaluate (defaults to ApexCloud sample handbook).",
    )
    parser.add_argument(
        "--gold-set",
        type=Path,
        default=PROJECT_ROOT / "data" / "gold_set.json",
        help="Path to the 20-question gold set JSON.",
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.35)
    args = parser.parse_args()

    if not args.pdf.exists():
        raise FileNotFoundError(f"PDF not found at {args.pdf}")

    cfg = get_config()
    pipeline = RAGPipeline(config=cfg)
    evaluator = GoldSetEvaluator(pipeline=pipeline, config=cfg)

    pages = pipeline.parse(args.pdf)
    gold_questions = evaluator.load_gold_set(args.gold_set)
    print(
        f"Evaluating {len(gold_questions)} gold questions across "
        f"{cfg.lab_chunk_sizes} tokens x {cfg.lab_overlap_pcts}% overlap "
        f"(top_k={args.top_k}, threshold={args.threshold})..."
    )

    report = evaluator.evaluate(
        doc_id="sample_handbook",
        filename=args.pdf.name,
        pages=pages,
        gold_questions=gold_questions,
        chunk_sizes=cfg.lab_chunk_sizes,
        overlap_pcts=cfg.lab_overlap_pcts,
        top_k=args.top_k,
        similarity_threshold=args.threshold,
        save_report=True,
    )

    print("\n" + "=" * 90)
    print("20-QUESTION GOLD SET BENCHMARK RESULTS")
    print("=" * 90)
    print(report.evidence_summary)
    print("-" * 90)
    header = (
        f"{'Rank':<5} {'Config':<22} {'Chunks':<7} {'Composite':<10} "
        f"{'Faithful':<10} {'PageAcc':<9} {'CiteRate':<9} {'Refusal':<9} {'Recall':<8}"
    )
    print(header)
    print("-" * 90)
    for idx, cr in enumerate(report.config_reports, start=1):
        print(
            f"{idx:<5} {cr.label:<22} {cr.total_chunks:<7} "
            f"{cr.composite_score * 100:>6.1f}%   "
            f"{cr.avg_faithfulness_score * 100:>6.1f}%   "
            f"{cr.page_accuracy_rate * 100:>5.1f}%   "
            f"{cr.citation_compliance_rate * 100:>5.1f}%   "
            f"{cr.refusal_accuracy_rate * 100:>5.1f}%   "
            f"{cr.avg_keyword_recall * 100:>5.1f}%"
        )
    print("=" * 90)
    print(f"Saved JSON report: {cfg.reports_dir / 'latest_gold_eval.json'}")
    print(f"Saved Markdown report: {cfg.reports_dir / 'gold_set_evidence_report.md'}")


if __name__ == "__main__":
    main()
