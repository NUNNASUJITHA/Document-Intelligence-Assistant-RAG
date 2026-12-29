"""Executive Enterprise Design System — clean, restrained, instant Dark/Light adaptive UI."""

from __future__ import annotations

import html
import re
from typing import Literal

ThemeMode = Literal["dark", "light"]

CHART_SERIES_DARK = ["#818CF8", "#34D399", "#60A5FA", "#A78BFA", "#FBBF24", "#F472B6", "#94A3B8"]
CHART_SERIES_LIGHT = ["#6366F1", "#10B981", "#3B82F6", "#8B5CF6", "#F59E0B", "#EC4899", "#64748B"]


def get_chart_sequence(mode: ThemeMode) -> list[str]:
    return CHART_SERIES_DARK if mode == "dark" else CHART_SERIES_LIGHT


EXECUTIVE_UI_CSS = """
<style>
/* Sidebar micro-section labels */
.sb-kicker {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    opacity: 0.58;
    margin: 14px 0 6px 0;
}
.sb-kicker:first-child {
    margin-top: 2px;
}

/* Executive top header bar — structured brand + live RAG telemetry HUD */
.ent-topbar {
    background: linear-gradient(
        115deg,
        rgba(99, 102, 241, 0.11) 0%,
        rgba(99, 102, 241, 0.04) 48%,
        rgba(16, 185, 129, 0.06) 100%
    );
    border: 1px solid rgba(129, 140, 248, 0.28);
    border-top: 2px solid rgba(99, 102, 241, 0.65);
    border-radius: 14px;
    padding: 14px 20px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
    flex-wrap: wrap;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
}
.ent-brand {
    display: flex;
    align-items: center;
    gap: 13px;
}
.ent-mark {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    background: linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #818CF8 100%);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.94rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.28);
    flex-shrink: 0;
}
.ent-title-wrap {
    display: flex;
    align-items: center;
    gap: 9px;
    flex-wrap: wrap;
}
.ent-title {
    font-size: 1.24rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: inherit;
    margin: 0;
    line-height: 1.2;
}
.ent-rag-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(99, 102, 241, 0.36);
    color: inherit;
}
.ent-hud {
    display: flex;
    align-items: stretch;
    gap: 0;
    flex-wrap: wrap;
    background: rgba(148, 163, 184, 0.07);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 11px;
    overflow: hidden;
}
.ent-hud-cell {
    padding: 7px 14px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 2px;
    border-right: 1px solid rgba(148, 163, 184, 0.18);
}
.ent-hud-cell:last-child {
    border-right: none;
}
.ent-hud-kicker {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    opacity: 0.56;
    line-height: 1.1;
}
.ent-hud-val {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.80rem;
    font-weight: 600;
    color: inherit;
    white-space: nowrap;
}
.ent-hud-mono {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
}
.ent-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.ent-dot-green { background: #10B981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.20); }
.ent-dot-rose  { background: #F43F5E; box-shadow: 0 0 0 3px rgba(244, 63, 94, 0.20); }
.ent-dot-slate { background: #94A3B8; }
.ent-mono {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    opacity: 0.75;
}

/* Executive Response Card */
.ent-card {
    background: rgba(148, 163, 184, 0.05);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 18px 20px;
    margin-top: 10px;
}
.ent-card-refusal {
    background: rgba(244, 63, 94, 0.06);
    border: 1px solid rgba(244, 63, 94, 0.28);
    border-radius: 12px;
    padding: 18px 20px;
    margin-top: 10px;
}
.ent-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
}
.ent-state-label {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.ent-state-ok { color: #10B981; }
.ent-state-refuse { color: #F43F5E; }
.ent-telemetry {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    opacity: 0.78;
}
.ent-question {
    font-size: 0.96rem;
    font-weight: 600;
    color: inherit;
    margin-bottom: 10px;
    line-height: 1.45;
}
.ent-answer {
    font-size: 0.91rem;
    line-height: 1.72;
    color: inherit;
    opacity: 0.92;
    white-space: pre-line;
}
.ent-cite {
    display: inline-block;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(99, 102, 241, 0.34);
    color: inherit;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 600;
    padding: 0px 7px;
    border-radius: 5px;
    margin: 0 2px;
    line-height: 1.55;
    vertical-align: baseline;
}
.ent-card-foot {
    margin-top: 14px;
    padding-top: 10px;
    border-top: 1px solid rgba(148, 163, 184, 0.16);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 0.75rem;
    opacity: 0.85;
}

/* Micro badges */
.ent-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 500;
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: inherit;
}
.ent-pill-pass {
    background: rgba(16, 185, 129, 0.13);
    border-color: rgba(16, 185, 129, 0.35);
    color: #10B981;
}
.ent-pill-fail {
    background: rgba(244, 63, 94, 0.13);
    border-color: rgba(244, 63, 94, 0.35);
    color: #F43F5E;
}

/* Evidence / Source Panel Cards */
.ent-panel-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
}
.ent-panel-title {
    font-size: 0.88rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: inherit;
}
.ent-src-card {
    background: rgba(148, 163, 184, 0.045);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
    transition: border-color 0.15s ease;
}
.ent-src-card:hover {
    border-color: rgba(99, 102, 241, 0.45);
}
.ent-src-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 6px;
}
.ent-src-meta {
    font-size: 0.75rem;
    font-weight: 500;
    opacity: 0.72;
    margin-bottom: 7px;
}
.ent-bar-track {
    width: 100%;
    height: 3px;
    background: rgba(148, 163, 184, 0.18);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 9px;
}
.ent-bar-pass { height: 100%; background: #10B981; border-radius: 999px; }
.ent-bar-fail { height: 100%; background: #F43F5E; border-radius: 999px; }
.ent-src-excerpt {
    background: rgba(148, 163, 184, 0.06);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 7px;
    padding: 9px 11px;
    font-size: 0.82rem;
    line-height: 1.56;
    color: inherit;
    opacity: 0.90;
    white-space: pre-wrap;
}

/* Understated empty state */
.ent-empty {
    background: rgba(148, 163, 184, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 11px;
    padding: 28px 20px;
    text-align: center;
    font-size: 0.86rem;
    line-height: 1.6;
    opacity: 0.78;
}
.ent-empty strong {
    display: block;
    font-size: 0.92rem;
    margin-bottom: 4px;
    opacity: 1;
}
</style>
"""

_BRAND_MONOGRAM = "DI"


def get_theme_css(_mode: ThemeMode = "dark") -> str:
    return EXECUTIVE_UI_CSS


def format_inline_citations(text: str) -> str:
    """Convert inline [Page X] markers into native Streamlit violet badges."""
    return re.sub(
        r"\[Page\s+(\d+)\]",
        r":violet-badge[Page \1]",
        text,
        flags=re.IGNORECASE,
    )


def format_citations_html(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(
        r"\[Page\s+(\d+)\]",
        r'<span class="ent-cite">Page \1</span>',
        escaped,
        flags=re.IGNORECASE,
    )


def render_hero_html(
    active_doc: dict | None,
    backend_ok: bool = True,
    top_k: int = 4,
    similarity_threshold: float = 0.35,
) -> str:
    if not backend_ok:
        hud_html = (
            '<div class="ent-hud">'
            '<div class="ent-hud-cell">'
            '<span class="ent-hud-kicker">Status</span>'
            '<span class="ent-hud-val"><span class="ent-dot ent-dot-rose"></span>Backend Offline</span>'
            "</div></div>"
        )
    elif active_doc:
        fname = active_doc["filename"]
        short_name = fname if len(fname) <= 30 else fname[:27].rstrip() + "..."
        hud_html = (
            '<div class="ent-hud">'
            '<div class="ent-hud-cell">'
            '<span class="ent-hud-kicker">Active Document</span>'
            f'<span class="ent-hud-val" title="{html.escape(fname)}">'
            f'<span class="ent-dot ent-dot-green"></span>{html.escape(short_name)}</span>'
            "</div>"
            '<div class="ent-hud-cell">'
            '<span class="ent-hud-kicker">Pages</span>'
            f'<span class="ent-hud-val ent-hud-mono">{active_doc["page_count"]}</span>'
            "</div>"
            '<div class="ent-hud-cell">'
            '<span class="ent-hud-kicker">FAISS Index</span>'
            f'<span class="ent-hud-val ent-hud-mono">{active_doc["chunk_count"]} chunks · {active_doc["chunk_size"]}t/{active_doc["overlap_pct"]}%</span>'
            "</div>"
            '<div class="ent-hud-cell">'
            '<span class="ent-hud-kicker">Guardrail</span>'
            f'<span class="ent-hud-val ent-hud-mono">Top-{top_k} · ≥ {similarity_threshold:.2f}</span>'
            "</div>"
            "</div>"
        )
    else:
        hud_html = (
            '<div class="ent-hud">'
            '<div class="ent-hud-cell">'
            '<span class="ent-hud-kicker">Active Document</span>'
            '<span class="ent-hud-val"><span class="ent-dot ent-dot-slate"></span>Awaiting PDF upload</span>'
            "</div>"
            '<div class="ent-hud-cell">'
            '<span class="ent-hud-kicker">Guardrail</span>'
            f'<span class="ent-hud-val ent-hud-mono">Top-{top_k} · ≥ {similarity_threshold:.2f}</span>'
            "</div>"
            "</div>"
        )

    return (
        '<div class="ent-topbar">'
        '<div class="ent-brand">'
        f'<div class="ent-mark">{_BRAND_MONOGRAM}</div>'
        '<div class="ent-title-wrap">'
        '<div class="ent-title">Document Intelligence Assistant</div>'
        '<span class="ent-rag-tag">RAG</span>'
        "</div>"
        "</div>"
        f"{hud_html}"
        "</div>"
    )


def render_answer_card_html(resp: dict, mode: ThemeMode = "dark") -> str:
    _ = mode
    q_safe = html.escape(resp["question"])
    sim = float(resp.get("top_similarity", 0.0))
    thresh = float(resp.get("similarity_threshold", 0.35))
    latency = float(resp.get("latency_ms", 0.0))

    if resp.get("refused"):
        ans_safe = html.escape(resp["answer"])
        reason = html.escape(resp.get("refusal_reason") or "Below similarity threshold.")
        return (
            '<div class="ent-card-refusal">'
            '<div class="ent-card-head">'
            '<span class="ent-state-label ent-state-refuse">'
            '<span class="ent-dot ent-dot-rose"></span>Refused · Insufficient Evidence</span>'
            f'<span class="ent-telemetry">Sim {sim:.3f} &lt; {thresh:.2f} · {latency:.0f} ms</span>'
            "</div>"
            f'<div class="ent-question">{q_safe}</div>'
            f'<div class="ent-answer">{ans_safe}</div>'
            '<div class="ent-card-foot">'
            f'<span class="ent-pill ent-pill-fail">{reason}</span>'
            "</div></div>"
        )

    ans_html = format_citations_html(resp["answer"])
    cited_pages = resp.get("cited_pages", [])
    pages_pills = "".join(
        f'<span class="ent-cite">Page {int(p)}</span>' for p in cited_pages
    )
    faith = float(resp.get("faithfulness_score", 1.0)) * 100.0
    faith_cls = "ent-pill-pass" if faith >= 85.0 else "ent-pill-fail"
    return (
        '<div class="ent-card">'
        '<div class="ent-card-head">'
        '<span class="ent-state-label ent-state-ok">'
        '<span class="ent-dot ent-dot-green"></span>Grounded Response</span>'
        f'<span class="ent-telemetry">Top Sim {sim:.3f} · {latency:.0f} ms</span>'
        "</div>"
        f'<div class="ent-question">{q_safe}</div>'
        f'<div class="ent-answer">{ans_html}</div>'
        '<div class="ent-card-foot">'
        f"<span>Citations: {pages_pills or 'None'}</span>"
        f'<span><span class="ent-pill {faith_cls}">Faithfulness {faith:.0f}%</span> '
        f'<span class="ent-mono">Threshold ≥ {thresh:.2f}</span></span>'
        "</div></div>"
    )


def render_source_card_html(src: dict) -> str:
    passed = bool(src.get("passed_threshold", True))
    sim = float(src.get("similarity_score", 0.0))
    pct = max(3, min(100, int(round(sim * 100))))
    pill_cls = "ent-pill-pass" if passed else "ent-pill-fail"
    bar_cls = "ent-bar-pass" if passed else "ent-bar-fail"
    status_txt = "Passed" if passed else "Filtered"

    return (
        '<div class="ent-src-card">'
        '<div class="ent-src-head">'
        f'<div><span class="ent-pill">#{src["rank"]}</span> '
        f'<span class="ent-cite">Page {src["page_number"]}</span></div>'
        f'<span class="ent-pill {pill_cls}">{sim:.3f} · {status_txt}</span>'
        "</div>"
        f'<div class="ent-src-meta">{html.escape(src["section"])} · {src["token_count"]} tokens</div>'
        f'<div class="ent-bar-track"><div class="{bar_cls}" style="width:{pct}%;"></div></div>'
        f'<div class="ent-src-excerpt">{html.escape(src["text"])}</div>'
        "</div>"
    )
