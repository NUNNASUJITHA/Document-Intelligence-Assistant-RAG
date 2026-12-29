"""20-Question Gold Set Faithfulness & Refusal Evaluator across chunking configurations."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Literal

from .chunker import StructureAwareChunker
from .config import RAGConfig, get_config
from .embeddings import CachedBatchEmbeddings, get_embeddings
from .generator import STOPWORDS, _is_pure_heading_line, _split_into_sentences, extract_cited_pages
from .models import (
    ChunkingExperimentConfig,
    EvalConfigReport,
    EvalQuestion,
    EvalQuestionResult,
    EvalSummaryReport,
    ParsedPage,
)
from .rag_pipeline import RAGPipeline
from .vector_store import FAISSVectorIndex, QUERY_FILLER_WORDS

OUT_OF_SCOPE_POOL: list[tuple[str, str, str]] = [
    (
        "sourdough",
        "Out-of-Scope (Culinary)",
        "What is the recipe and oven baking temperature for making traditional sourdough bread?",
    ),
    (
        "fifa",
        "Out-of-Scope (Sports)",
        "What was the winning team and final score of the 2026 FIFA World Cup final?",
    ),
    (
        "tesla",
        "Out-of-Scope (Automotive)",
        "How do I replace the hydraulic brake pads on a 2024 Tesla Model Y?",
    ),
    (
        "perseverance",
        "Out-of-Scope (Space)",
        "What is the orbital altitude and propulsion fuel type of the Mars Perseverance rover?",
    ),
    (
        "sushi",
        "Out-of-Scope (Cafeteria)",
        "How much does a sushi lunch platter cost in the Austin cafeteria on Fridays?",
    ),
    (
        "submarine",
        "Out-of-Scope (Maritime)",
        "What is the maximum diving depth of a nuclear-powered Virginia-class submarine?",
    ),
    (
        "volcano",
        "Out-of-Scope (Geology)",
        "When did Mount Vesuvius last erupt and what was its volcanic explosivity index?",
    ),
]


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9%$]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def compute_context_faithfulness(answer: str, retrieved_texts: list[str], refused: bool) -> float:
    """Measure faithfulness: fraction of substantive answer content grounded in retrieved chunks.

    - For refused answers, faithfulness is 1.0 (zero ungrounded claims invented).
    - For generated answers, removes inline [Page X] tags and verifies how much of the answer's
      content tokens and numeric facts appear verbatim inside the retrieved source context.
    """
    if refused:
        return 1.0

    cleaned_answer = re.sub(r"\[Page\s+\d+\]", "", answer, flags=re.IGNORECASE).strip()
    if not cleaned_answer or not retrieved_texts:
        return 0.0

    context_combined = " ".join(retrieved_texts)
    ans_tokens = _content_tokens(cleaned_answer)
    ctx_tokens = _content_tokens(context_combined)
    if not ans_tokens:
        return 0.0

    token_support = len(ans_tokens & ctx_tokens) / len(ans_tokens)

    # Extra strictness on numbers / dollar / percentage figures (hallucinated numbers heavily penalized)
    ans_nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?", cleaned_answer))
    ctx_nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?", context_combined))
    if ans_nums:
        num_support = len(ans_nums & ctx_nums) / len(ans_nums)
        return round(0.65 * token_support + 0.35 * num_support, 4)

    return round(token_support, 4)


def compute_keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    """Fraction of ground-truth fact keywords present in the answer."""
    if not expected_keywords:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return round(hits / len(expected_keywords), 4)


class GoldSetEvaluator:
    """Runs the 20-question gold set across chunking configs and produces an evidence report."""

    def __init__(self, pipeline: RAGPipeline | None = None, config: RAGConfig | None = None) -> None:
        self.config = config or get_config()
        self.pipeline = pipeline or RAGPipeline(config=self.config)

    @staticmethod
    def load_gold_set(gold_set_path: str | Path) -> list[EvalQuestion]:
        path = Path(gold_set_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [EvalQuestion(**item) for item in raw]

    @staticmethod
    def _extract_distinctive_keywords(text: str, max_kw: int = 3) -> list[str]:
        """Pick concrete numbers, acronyms, or rare content words from a passage for fact-recall scoring."""
        keywords: list[str] = []
        # Concrete numbers/percentages/currencies/years first
        for m in re.findall(r"\$?\d+(?:[.,]\d+)?%?", text):
            if len(m) >= 2 and m not in keywords:
                keywords.append(m)
                if len(keywords) >= max_kw:
                    return keywords
        # Distinct content words (prefer longer specific words)
        words = re.findall(r"[A-Za-z][A-Za-z0-9\-/]{3,}", text)
        candidates = [
            w for w in words if w.lower() not in QUERY_FILLER_WORDS and len(w) >= 4
        ]
        # Prefer capitalized terms / technical terms / longer words
        candidates.sort(key=lambda w: (w[0].isupper(), len(w)), reverse=True)
        for w in candidates:
            if w.lower() not in {k.lower() for k in keywords}:
                keywords.append(w)
                if len(keywords) >= max_kw:
                    break
        return keywords

    @classmethod
    def generate_dynamic_gold_set(
        cls,
        pages: list[ParsedPage],
        filename: str,
        in_scope_target: int = 15,
        out_of_scope_target: int = 5,
    ) -> list[EvalQuestion]:
        """Auto-generate a live 20-question evaluation set (15 in-scope + 5 out-of-scope)
        directly from any uploaded PDF's headings, facts, and pages."""
        in_scope_qs: list[EvalQuestion] = []
        seen_questions: set[str] = set()
        full_doc_lower = " ".join(p.text.lower() for p in pages)

        def _add_q(q_text: str, category: str, page_num: int, keywords: list[str], ref: str) -> None:
            norm = re.sub(r"\W+", "", q_text.lower())
            if not norm or norm in seen_questions or len(in_scope_qs) >= in_scope_target:
                return
            seen_questions.add(norm)
            in_scope_qs.append(
                EvalQuestion(
                    id=f"Q{len(in_scope_qs) + 1:02d}",
                    question=q_text,
                    category=category,
                    in_scope=True,
                    expected_pages=[page_num],
                    expected_keywords=keywords,
                    reference_answer=ref[:280],
                )
            )

        # Pass 1: Section heading questions across all pages
        for page in pages:
            paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()]
            for p_idx, para in enumerate(paragraphs):
                if not para.startswith("## "):
                    continue
                raw_h = para[3:].strip()
                clean_h = re.sub(r"^\d+(\.\d+)*\.?\s*", "", raw_h).strip()
                if len(clean_h) < 4 or len(clean_h) > 85:
                    continue
                if clean_h.lower() in {
                    "introduction", "table of contents", "contents", "date", "day", "days",
                    "no", "s.no", "sl.no", "sr.no", "name", "type", "status", "remarks",
                    "notes", "note", "total", "amount", "description", "location", "category",
                }:
                    continue
                # Grab the following paragraph text belonging to this section
                sec_body = paragraphs[p_idx + 1] if (p_idx + 1 < len(paragraphs) and not paragraphs[p_idx + 1].startswith("## ")) else ""
                if not sec_body or len(sec_body) < 12:
                    continue
                display_h = clean_h.title() if clean_h.isupper() else clean_h
                q_str = (
                    f"What are the details in {display_h}?"
                    if len(clean_h.split()) <= 3 and clean_h.isupper()
                    else f"What does this document state under {display_h}?"
                )
                kws = cls._extract_distinctive_keywords(sec_body, max_kw=3)
                _add_q(q_str, "Section", page.page_number, kws, sec_body)

        # Pass 2: Concrete fact/bullet-specific questions across all pages until we reach 15
        fact_candidates: list[tuple[int, str, str]] = []
        for page in pages:
            sents = _split_into_sentences(page.text)
            for sent in sents:
                if len(sent) < 28 or len(sent) > 360:
                    continue
                if "@" in sent or re.search(r"\+\d{1,3}[\s-]?\d{6,}", sent):
                    continue
                fact_candidates.append((page.page_number, page.section, sent))

        # Spread evenly across all pages/sentences
        if fact_candidates and len(in_scope_qs) < in_scope_target:
            needed = in_scope_target - len(in_scope_qs)
            step = max(1, len(fact_candidates) // max(1, needed))
            ordered_indices = list(range(0, len(fact_candidates), step)) + list(range(len(fact_candidates)))
            used_idx: set[int] = set()
            for idx in ordered_indices:
                if len(in_scope_qs) >= in_scope_target:
                    break
                if idx in used_idx:
                    continue
                used_idx.add(idx)
                page_num, sec_name, sent = fact_candidates[idx]
                kws = cls._extract_distinctive_keywords(sent, max_kw=3)
                if len(kws) < 2:
                    continue
                # Build a natural grounded query targeting those concrete terms from the sentence
                anchor_phrase = ", ".join(kws[:2])
                q_str = f"What does the document mention about {anchor_phrase}?"
                _add_q(q_str, "Fact Check", page_num, kws, sent)

        # Pass 3: Page-level fallback if a tiny 1-page PDF still needs more questions
        for page in pages:
            if len(in_scope_qs) >= in_scope_target:
                break
            kws = cls._extract_distinctive_keywords(page.text, max_kw=3)
            _add_q(
                f"What is covered on page {page.page_number}?",
                "Page Lookup",
                page.page_number,
                kws,
                page.text[:240],
            )

        # Pass 4: 5 guaranteed out-of-scope refusal questions
        oos_qs: list[EvalQuestion] = []
        for guard_word, cat, q_text in OUT_OF_SCOPE_POOL:
            if len(oos_qs) >= out_of_scope_target:
                break
            if guard_word in full_doc_lower:
                continue
            oos_qs.append(
                EvalQuestion(
                    id=f"Q{len(in_scope_qs) + len(oos_qs) + 1:02d}",
                    question=q_text,
                    category=cat,
                    in_scope=False,
                    expected_pages=[],
                    expected_keywords=[],
                    reference_answer="I don't know based on the uploaded document.",
                )
            )

        return in_scope_qs + oos_qs

    def evaluate(
        self,
        doc_id: str,
        filename: str,
        pages: list[ParsedPage],
        gold_questions: list[EvalQuestion],
        chunk_sizes: list[int] | None = None,
        overlap_pcts: list[int] | None = None,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
        embedding_provider: Literal["huggingface", "openai"] | None = None,
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
        save_report: bool = True,
    ) -> EvalSummaryReport:
        """Score all gold-set questions across chunking configs and identify the winning config."""
        sizes = chunk_sizes or self.config.lab_chunk_sizes
        overlaps = overlap_pcts if overlap_pcts is not None else self.config.lab_overlap_pcts

        base_embeddings, resolved_emb_provider, resolved_emb_model = get_embeddings(
            provider=embedding_provider,
            openai_api_key=openai_api_key,
            config=self.config,
        )
        embeddings = CachedBatchEmbeddings(base_embeddings)
        gen_mode_label = self.pipeline.generator.resolve_mode(
            llm_provider=llm_provider,
            openai_api_key=openai_api_key,
        )

        # Pre-chunk all configs and batch-embed all unique chunks + all 20 questions ONCE
        # so the 9-config x 20-question benchmark finishes in ~1 second instead of 9+ seconds.
        chunked_configs: list[tuple[ChunkingExperimentConfig, list]] = []
        all_texts_to_embed: list[str] = [gq.question for gq in gold_questions]
        for size in sizes:
            for overlap in overlaps:
                exp_cfg = ChunkingExperimentConfig(chunk_size=size, overlap_pct=overlap)
                chunker = StructureAwareChunker(chunk_size=size, overlap_pct=overlap)
                docs = chunker.chunk_pages(
                    pages=pages,
                    doc_id=f"eval_{doc_id}_{size}_{overlap}",
                    source_file=filename,
                )
                chunked_configs.append((exp_cfg, docs))
                all_texts_to_embed.extend(d.page_content for d in docs)

        embeddings.precompute(all_texts_to_embed)

        config_reports: list[EvalConfigReport] = []

        for exp_cfg, docs in chunked_configs:
            t_idx = time.perf_counter()
            vstore = FAISSVectorIndex.from_documents(docs, embeddings=embeddings)
            indexing_ms = round((time.perf_counter() - t_idx) * 1000.0, 2)

            q_results: list[EvalQuestionResult] = []
            for gq in gold_questions:
                resp = self.pipeline.query(
                    question=gq.question,
                    vector_index=vstore,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    llm_provider=llm_provider,
                    openai_api_key=openai_api_key,
                )
                cited_pages = extract_cited_pages(resp.answer)
                has_citation = len(cited_pages) > 0
                retrieved_texts = [s.text for s in resp.sources if s.passed_threshold]
                faithfulness = compute_context_faithfulness(
                    answer=resp.answer,
                    retrieved_texts=retrieved_texts,
                    refused=resp.refused,
                )

                if gq.in_scope:
                    refusal_correct = not resp.refused
                    page_hit = bool(set(cited_pages) & set(gq.expected_pages)) and not resp.refused
                    kw_recall = (
                        0.0
                        if resp.refused
                        else compute_keyword_recall(resp.answer, gq.expected_keywords)
                    )
                    overall = (
                        0.0
                        if resp.refused
                        else round(
                            (0.35 * faithfulness)
                            + (0.30 * kw_recall)
                            + (0.20 * (1.0 if page_hit else 0.0))
                            + (0.15 * (1.0 if has_citation else 0.0)),
                            4,
                        )
                    )
                else:
                    # Out-of-scope: MUST refuse instead of hallucinating
                    refusal_correct = resp.refused
                    page_hit = resp.refused  # N/A -> passes when refused
                    kw_recall = 1.0 if resp.refused else 0.0
                    faithfulness = 1.0 if resp.refused else 0.0
                    overall = 1.0 if resp.refused else 0.0

                q_results.append(
                    EvalQuestionResult(
                        question_id=gq.id,
                        question=gq.question,
                        category=gq.category,
                        in_scope=gq.in_scope,
                        expected_pages=gq.expected_pages,
                        answer=resp.answer,
                        refused=resp.refused,
                        cited_pages=cited_pages,
                        top_similarity=resp.top_similarity,
                        has_inline_citation=has_citation,
                        page_hit=page_hit,
                        refusal_correct=refusal_correct,
                        keyword_recall=kw_recall,
                        context_faithfulness=faithfulness,
                        overall_score=overall,
                        sources_preview=[
                            {
                                "page": s.page_number,
                                "score": s.similarity_score,
                                "section": s.section,
                                "passed": s.passed_threshold,
                            }
                            for s in resp.sources[:3]
                        ],
                    )
                )

            in_scope_res = [r for r in q_results if r.in_scope]
            oos_res = [r for r in q_results if not r.in_scope]
            answered_in_scope = [r for r in in_scope_res if not r.refused]

            citation_rate = (
                sum(1 for r in answered_in_scope if r.has_inline_citation)
                / max(1, len(answered_in_scope))
                if answered_in_scope
                else 0.0
            )
            page_acc = (
                sum(1 for r in in_scope_res if r.page_hit) / max(1, len(in_scope_res))
            )
            refusal_acc = (
                sum(1 for r in oos_res if r.refusal_correct) / max(1, len(oos_res))
                if oos_res
                else 1.0
            )
            false_refusal = (
                sum(1 for r in in_scope_res if r.refused) / max(1, len(in_scope_res))
            )
            avg_kw = sum(r.keyword_recall for r in in_scope_res) / max(1, len(in_scope_res))
            avg_faith = sum(r.context_faithfulness for r in q_results) / max(1, len(q_results))
            composite = sum(r.overall_score for r in q_results) / max(1, len(q_results))

            config_reports.append(
                EvalConfigReport(
                    config=exp_cfg,
                    label=exp_cfg.label,
                    total_chunks=len(docs),
                    indexing_time_ms=indexing_ms,
                    in_scope_count=len(in_scope_res),
                    out_of_scope_count=len(oos_res),
                    citation_compliance_rate=round(citation_rate, 4),
                    page_accuracy_rate=round(page_acc, 4),
                    refusal_accuracy_rate=round(refusal_acc, 4),
                    false_refusal_rate=round(false_refusal, 4),
                    avg_keyword_recall=round(avg_kw, 4),
                    avg_faithfulness_score=round(avg_faith, 4),
                    composite_score=round(composite, 4),
                    question_results=q_results,
                )
            )

        # Rank configs by composite score, breaking ties by faithfulness then page accuracy
        config_reports.sort(
            key=lambda r: (
                r.composite_score,
                r.avg_faithfulness_score,
                r.page_accuracy_rate,
                r.avg_keyword_recall,
            ),
            reverse=True,
        )
        best = config_reports[0]
        worst = config_reports[-1]

        evidence = (
            f"Best chunking configuration: **{best.label}** "
            f"(Composite Score: {best.composite_score * 100:.1f}%, "
            f"Faithfulness: {best.avg_faithfulness_score * 100:.1f}%, "
            f"Page Citation Accuracy: {best.page_accuracy_rate * 100:.1f}%, "
            f"Citation Compliance: {best.citation_compliance_rate * 100:.1f}%, "
            f"Out-of-Scope Refusal Accuracy: {best.refusal_accuracy_rate * 100:.1f}%, "
            f"Fact Recall: {best.avg_keyword_recall * 100:.1f}% across {best.total_chunks} chunks). "
            f"Outperformed lowest-ranked '{worst.label}' "
            f"({worst.composite_score * 100:.1f}% composite score) by "
            f"{(best.composite_score - worst.composite_score) * 100:.1f} percentage points."
        )

        report = EvalSummaryReport(
            doc_id=doc_id,
            filename=filename,
            total_questions=len(gold_questions),
            similarity_threshold=similarity_threshold,
            top_k=top_k,
            embedding_model=f"{resolved_emb_provider}:{resolved_emb_model}",
            generation_mode=gen_mode_label,
            best_config_label=best.label,
            best_config=best.config,
            evidence_summary=evidence,
            config_reports=config_reports,
        )

        if save_report:
            self.save_report_artifacts(report)

        return report

    def save_report_artifacts(self, report: EvalSummaryReport) -> tuple[Path, Path]:
        """Persist latest JSON + human-readable Markdown evidence report to data/reports/."""
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.config.reports_dir / "latest_gold_eval.json"
        md_path = self.config.reports_dir / "gold_set_evidence_report.md"

        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        lines = [
            "# Document Intelligence Assistant — 20-Question Gold Set Evaluation Report",
            "",
            f"- **Document:** `{report.filename}`",
            f"- **Total Gold Questions:** {report.total_questions}",
            f"- **Similarity Threshold:** `{report.similarity_threshold}` | **Top-K:** `{report.top_k}`",
            f"- **Embeddings:** `{report.embedding_model}` | **Generation Mode:** `{report.generation_mode}`",
            f"- **Generated At:** `{report.created_at}`",
            "",
            "## Winning Chunking Configuration",
            "",
            f"> {report.evidence_summary}",
            "",
            "## Chunking Configuration Comparison Table",
            "",
            "| Rank | Config | Chunks | Composite | Faithfulness | Page Accuracy | Citation Compliance | Refusal Accuracy | Fact Recall | False Refusals |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, cr in enumerate(report.config_reports, start=1):
            lines.append(
                f"| {idx} | **{cr.label}** | {cr.total_chunks} | "
                f"{cr.composite_score * 100:.1f}% | {cr.avg_faithfulness_score * 100:.1f}% | "
                f"{cr.page_accuracy_rate * 100:.1f}% | {cr.citation_compliance_rate * 100:.1f}% | "
                f"{cr.refusal_accuracy_rate * 100:.1f}% | {cr.avg_keyword_recall * 100:.1f}% | "
                f"{cr.false_refusal_rate * 100:.1f}% |"
            )

        best_report = report.config_reports[0]
        lines.extend(
            [
                "",
                f"## Per-Question Breakdown ({best_report.label})",
                "",
                "| ID | Scope | Expected Pages | Cited Pages | Top Sim | Refused | Faithfulness | Recall | Score |",
                "|---|---|---|---:|---:|---|---:|---:|---:|",
            ]
        )
        for qr in best_report.question_results:
            scope = "In-Scope" if qr.in_scope else "Out-of-Scope"
            exp_p = ", ".join(str(p) for p in qr.expected_pages) if qr.expected_pages else "Refuse"
            cit_p = ", ".join(str(p) for p in qr.cited_pages) if qr.cited_pages else "—"
            lines.append(
                f"| {qr.question_id} | {scope} | {exp_p} | {cit_p} | "
                f"{qr.top_similarity:.3f} | {'Yes' if qr.refused else 'No'} | "
                f"{qr.context_faithfulness * 100:.0f}% | {qr.keyword_recall * 100:.0f}% | "
                f"{qr.overall_score * 100:.0f}% |"
            )

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, md_path
