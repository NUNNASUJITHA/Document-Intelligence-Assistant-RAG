"""Streamlit Frontend Layer — Document Intelligence Assistant (Use Case 03).

Executive dual-mode (Dark / Light) workspace built for speed (@st.fragment) and clarity:
  1. Runtime PDF upload (auto-indexed) -> PyMuPDF -> Structure-aware Chunking -> FAISS
  2. Grounded Q&A with inline [Page X] citations, threshold refusal & Source Panel
  3. Chunking Lab comparing 256 / 512 / 1024 tokens & 0–20% overlap on identical questions
  4. 20-Question Gold Set faithfulness evaluation reporting the winning config with evidence
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import BackendAPIClient, DEFAULT_BACKEND_URL
from frontend.styles import (
    ThemeMode,
    format_inline_citations,
    get_chart_sequence,
    get_theme_css,
    render_answer_card_html,
    render_hero_html,
    render_source_card_html,
)

st.set_page_config(
    page_title="Document Intelligence Assistant — RAG",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded",
)

active_theme: ThemeMode = "light" if st.context.theme.type == "light" else "dark"
st.html(get_theme_css(active_theme))


@st.cache_resource
def get_api_client(base_url: str) -> BackendAPIClient:
    """Reuse a single HTTP keep-alive client across all reruns."""
    return BackendAPIClient(base_url=base_url)


@st.cache_data(ttl=15)
def fetch_latest_eval_cached(base_url: str) -> dict | None:
    return get_api_client(base_url).get_latest_evaluation()


def _copy_button_html(text: str, mode: ThemeMode) -> str:
    """One-click copy icon (Streamlit has no native clipboard button)."""
    color = "#475569" if mode == "light" else "#cbd5e1"
    # margin:0 + overflow:hidden: otherwise the tiny iframe shows scrollbars on Windows/Linux.
    return f"""
<style>html,body{{margin:0;padding:0;overflow:hidden;background:transparent}}</style>
<button id="c" title="Copy answer" style="all:unset;cursor:pointer;width:32px;height:32px;
  display:flex;align-items:center;justify-content:center;border-radius:8px;color:{color}">
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
    stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/>
    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
</button>
<script>
const b = document.getElementById("c"), txt = {json.dumps(text).replace("</", "<\\/")};
b.onmouseenter = () => b.style.background = "rgba(148,163,184,.18)";
b.onmouseleave = () => b.style.background = "transparent";
b.onclick = async () => {{
  try {{ await navigator.clipboard.writeText(txt); }}
  catch (e) {{ const t = document.createElement("textarea"); t.value = txt;
    document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove(); }}
  b.innerHTML = "&#10003;"; setTimeout(() => location.reload(), 1200);
}};
</script>"""


def init_state() -> None:
    defaults = {
        "backend_url": DEFAULT_BACKEND_URL,
        "chat_history_by_doc": {},
        "selected_history_idx": 0,
        "lab_result_by_doc": {},
        "eval_report_by_doc": {},
        "pending_question": None,
        "last_auto_indexed_file": None,
        "answer_seq": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def style_chart(fig, y_range: list[float] | None = None):
    """Apply minimal executive chart layout inheriting native Streamlit Dark/Light axes."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=38, b=14),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        bargap=0.34,
    )
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(range=y_range)
    return fig


init_state()
client = get_api_client(st.session_state["backend_url"])

backend_ok = False
backend_error = ""
try:
    client.health()
    backend_ok = True
except Exception as exc:
    backend_error = str(exc)

# =============================================================================
# Sidebar — Executive Control Rail
# =============================================================================
with st.sidebar:
    st.html('<div class="sb-kicker">Document Ingestion</div>')

    if not backend_ok:
        st.error(
            f"Start FastAPI on `{st.session_state['backend_url']}`:\n\n"
            "`uvicorn backend.main:app --port 8000`",
            title="Backend offline",
            icon=":material/cloud_off:",
        )

    uploaded_file = st.file_uploader(
        "Upload PDF document",
        type=["pdf"],
        key="pdf_uploader",
        label_visibility="collapsed",
        help="Automatically parsed, chunked, embedded, and indexed in FAISS on upload.",
    )

    st.html('<div class="sb-kicker">Chunking Strategy</div>')
    ingest_chunk_size = st.segmented_control(
        "Chunk size (tokens)",
        options=[256, 512, 1024],
        default=256,
        selection_mode="single",
        key="ingest_chunk_size",
    ) or 256

    ingest_overlap_pct = st.segmented_control(
        "Overlap (%)",
        options=[0, 10, 20],
        default=10,
        selection_mode="single",
        format_func=lambda v: f"{v}%",
        key="ingest_overlap_pct",
    )
    if ingest_overlap_pct is None:
        ingest_overlap_pct = 10

    c_idx, c_smp = st.columns(2, gap="small")
    with c_idx:
        index_clicked = st.button(
            "Re-index",
            icon=":material/refresh:",
            type="primary",
            width="stretch",
            disabled=(not backend_ok or uploaded_file is None),
            key="btn_index_pdf",
        )
    with c_smp:
        sample_clicked = st.button(
            "Sample PDF",
            icon=":material/library_books:",
            width="stretch",
            disabled=not backend_ok,
            key="btn_load_sample",
            help="Load the 12-page ApexCloud Enterprise Handbook PDF.",
        )

    st.html('<div class="sb-kicker">Retrieval &amp; Guardrails</div>')
    top_k = st.slider("Top-K passages", min_value=1, max_value=10, value=4, key="slider_top_k")
    similarity_threshold = st.slider(
        "Similarity threshold",
        min_value=0.05,
        max_value=0.85,
        value=0.35,
        step=0.05,
        key="slider_threshold",
        help="Minimum cosine similarity required to answer. Below this value, the system refuses.",
    )

embedding_provider = "huggingface"
llm_provider = "auto"
openai_api_key = ""

# Auto-index newly uploaded PDF OR re-index on button click
upload_signature = (
    (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
)
if upload_signature is None:
    st.session_state["last_auto_indexed_file"] = None

should_auto_index = (
    backend_ok
    and uploaded_file is not None
    and upload_signature != st.session_state.get("last_auto_indexed_file")
)

if backend_ok and uploaded_file is not None and (index_clicked or should_auto_index):
    with st.spinner(f"Indexing '{uploaded_file.name}' into FAISS..."):
        try:
            doc_info = client.upload_pdf(
                filename=uploaded_file.name,
                file_bytes=uploaded_file.getvalue(),
                chunk_size=ingest_chunk_size,
                overlap_pct=ingest_overlap_pct,
                embedding_provider=embedding_provider,
            )
            st.session_state["last_auto_indexed_file"] = upload_signature
            st.session_state["active_doc_select"] = doc_info["doc_id"]
            st.session_state["selected_history_idx"] = 0
            st.toast(
                f"Indexed {doc_info['filename']} ({doc_info['page_count']} pages, {doc_info['chunk_count']} chunks)",
                icon=":material/check_circle:",
            )
            st.rerun()
        except Exception as exc:
            st.session_state["last_auto_indexed_file"] = upload_signature
            st.sidebar.error(str(exc), icon=":material/error:")

if backend_ok and sample_clicked:
    with st.spinner("Indexing 12-page sample handbook..."):
        try:
            doc_info = client.load_sample_pdf(
                chunk_size=ingest_chunk_size,
                overlap_pct=ingest_overlap_pct,
                embedding_provider=embedding_provider,
            )
            st.session_state["active_doc_select"] = doc_info["doc_id"]
            st.session_state["selected_history_idx"] = 0
            st.toast(
                f"Loaded {doc_info['filename']} ({doc_info['page_count']} pages, {doc_info['chunk_count']} chunks)",
                icon=":material/check_circle:",
            )
            st.rerun()
        except Exception as exc:
            st.sidebar.error(str(exc), icon=":material/error:")

# Active document selector
documents: list[dict] = client.list_documents() if backend_ok else []
active_doc: dict | None = None

with st.sidebar:
    st.html('<div class="sb-kicker">Active Knowledge Base</div>')
    if documents:
        doc_map = {d["doc_id"]: d for d in documents}
        doc_ids = list(doc_map.keys())
        if st.session_state.get("active_doc_select") not in doc_map:
            st.session_state["active_doc_select"] = doc_ids[0]

        sel_col, del_col = st.columns([4.4, 1.0], vertical_alignment="bottom")
        with sel_col:
            selected_doc_id = st.selectbox(
                "Active document",
                options=doc_ids,
                format_func=lambda did: (
                    f"{doc_map[did]['filename']} ({doc_map[did]['chunk_size']}t/{doc_map[did]['overlap_pct']}%)"
                ),
                key="active_doc_select",
                label_visibility="collapsed",
            )
        active_doc = doc_map[selected_doc_id]
        with del_col:
            if st.button(
                "",
                icon=":material/delete:",
                help="Remove active document from index",
                width="stretch",
                key="btn_delete_doc",
            ):
                try:
                    client.delete_document(active_doc["doc_id"])
                    st.session_state.pop("active_doc_select", None)
                    st.session_state["chat_history_by_doc"].pop(active_doc["doc_id"], None)
                    st.session_state["selected_history_idx"] = 0
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")
        st.caption(
            f"{active_doc['page_count']} pages · {active_doc['chunk_count']} chunks · "
            f"{active_doc['total_tokens']:,} tokens"
        )
    else:
        st.session_state.pop("active_doc_select", None)
        st.caption("Upload a PDF above or click **Sample PDF**.")

# =============================================================================
# Executive Top Bar
# =============================================================================
st.html(
    render_hero_html(
        active_doc,
        backend_ok=backend_ok,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
)

if not backend_ok:
    st.warning(
        f"Unable to reach FastAPI backend ({backend_error}). Start it with `.\\start_app.ps1` or `python start_app.py`.",
        title="Backend required",
        icon=":material/info:",
    )
    st.stop()

# =============================================================================
# 3 Focused Executive Tabs (Gated + Fragment-Optimized)
# =============================================================================
tab_qa, tab_lab, tab_eval = st.tabs(
    [
        ":material/chat: Workspace & Sources",
        ":material/science: Chunking Lab",
        ":material/verified: 20-Question Evaluation",
    ],
    on_change="rerun",
)


@st.fragment
def render_qa_workspace(
    doc: dict,
    k_val: int,
    threshold_val: float,
    llm_mode: str,
    api_key_val: str,
    theme_mode: ThemeMode,
) -> None:
    """Isolated fragment for sub-300 ms Q&A and live evidence inspection."""
    col_qa, col_src = st.columns([1.42, 1.0], gap="large")

    with col_qa:
        with st.form("rag_query_form", clear_on_submit=True):
            in_col, btn_col = st.columns([4.6, 1.0], vertical_alignment="bottom")
            with in_col:
                user_question = st.text_input(
                    "Ask a question about the active document",
                    placeholder="Ask about specific clauses, metrics, sections, or page numbers...",
                    key="rag_question_input",
                )
            with btn_col:
                submitted = st.form_submit_button(
                    "Ask",
                    icon=":material/arrow_forward:",
                    type="primary",
                    width="stretch",
                )

        # Suggested document-specific questions + refusal test
        doc_samples = doc.get("sample_questions") or [
            "What is covered on page 1?",
            "What are the main policies or key figures in this document?",
        ]
        st.caption("Suggested queries")
        s_cols = st.columns(2, gap="small")
        for s_idx, sample_q in enumerate(doc_samples[:3]):
            col_target = s_cols[s_idx % 2]
            short_lbl = sample_q if len(sample_q) <= 50 else sample_q[:47].rstrip() + "..."
            if col_target.button(
                short_lbl,
                icon=":material/subdirectory_arrow_right:",
                width="stretch",
                key=f"sample_q_{doc['doc_id']}_{s_idx}",
                help=sample_q,
            ):
                st.session_state["pending_question"] = sample_q

        refusal_col = s_cols[len(doc_samples[:3]) % 2]
        if refusal_col.button(
            "Out-of-scope refusal test",
            icon=":material/shield:",
            width="stretch",
            key=f"quick_out_of_scope_{doc['doc_id']}",
            help="Asks an unrelated question (sourdough bread recipe) to verify threshold refusal.",
        ):
            st.session_state["pending_question"] = (
                "What is the recipe and oven baking temperature for making traditional sourdough bread?"
            )

        question_to_run = None
        if submitted and user_question.strip():
            question_to_run = user_question.strip()
        elif st.session_state.get("pending_question"):
            question_to_run = st.session_state.pop("pending_question")

        if question_to_run:
            try:
                resp = client.query(
                    doc_id=doc["doc_id"],
                    question=question_to_run,
                    top_k=k_val,
                    similarity_threshold=threshold_val,
                    llm_provider=llm_mode,
                    openai_api_key=api_key_val or None,
                )
                doc_hist = st.session_state["chat_history_by_doc"].setdefault(doc["doc_id"], [])
                st.session_state["answer_seq"] += 1
                resp["answer_id"] = st.session_state["answer_seq"]
                doc_hist.insert(0, resp)
                st.session_state["selected_history_idx"] = 0
            except Exception as exc:
                st.error(str(exc), icon=":material/error:")

        history: list[dict] = st.session_state["chat_history_by_doc"].get(doc["doc_id"], [])
        if history:
            idx = min(st.session_state["selected_history_idx"], len(history) - 1)
            current = history[idx]
            st.html(render_answer_card_html(current, mode=theme_mode))

            # Answer toolbar: copy · like · dislike · regenerate (feedback: 1 = 👍, 0 = 👎).
            aid = current.get("answer_id", idx)
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.iframe(_copy_button_html(current["answer"], theme_mode), height=34, width=40)
                for value, icon, tip in ((1, "thumb_up", "Helpful"), (0, "thumb_down", "Not helpful")):
                    if st.button(
                        "",
                        icon=f":material/{icon}:",
                        type="primary" if current.get("feedback") == value else "tertiary",
                        help=tip,
                        key=f"fb_{value}_{aid}",
                    ):
                        # Clicking the selected thumb again clears the rating.
                        current["feedback"] = None if current.get("feedback") == value else value
                        if current["feedback"] is not None:
                            st.toast(f"Thanks — marked as {tip.lower()}.", icon=f":material/{icon}:")
                        st.rerun(scope="fragment")
                if st.button("", icon=":material/refresh:", type="tertiary", help="Regenerate", key=f"regen_{aid}"):
                    try:
                        with st.spinner("Regenerating..."):
                            new_resp = client.query(
                                doc_id=doc["doc_id"],
                                question=current["question"],
                                top_k=k_val,
                                similarity_threshold=threshold_val,
                                llm_provider=llm_mode,
                                openai_api_key=api_key_val or None,
                            )
                        st.session_state["answer_seq"] += 1
                        new_resp["answer_id"] = st.session_state["answer_seq"]
                        history[idx] = new_resp
                        st.rerun(scope="fragment")
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

            if len(history) > 1:
                with st.expander(f"Query history ({len(history)})", icon=":material/history:"):
                    for h_idx, item in enumerate(history[:8]):
                        badge = (
                            ":red-badge[Refused]"
                            if item["refused"]
                            else f":green-badge[{item['top_similarity']:.2f}]"
                        )
                        h_c1, h_c2 = st.columns([4.4, 1.0], vertical_alignment="center")
                        with h_c1:
                            st.markdown(f"{badge} {item['question']}")
                        with h_c2:
                            if st.button(
                                "Active" if h_idx == idx else "View",
                                width="stretch",
                                disabled=(h_idx == idx),
                                key=f"hist_btn_{h_idx}",
                            ):
                                st.session_state["selected_history_idx"] = h_idx
                                st.rerun(scope="fragment")
        else:
            st.html(
                '<div class="ent-empty">'
                "<strong>Ready to analyze document</strong>"
                "Enter a question above or select a suggested query. "
                "Answers are grounded strictly in retrieved passages with inline page citations."
                "</div>"
            )

    with col_src:
        history = st.session_state["chat_history_by_doc"].get(doc["doc_id"], [])
        if not history:
            st.html(
                '<div class="ent-panel-header">'
                '<span class="ent-panel-title">Retrieved Evidence</span>'
                f'<span class="ent-mono">Top-{k_val} · ≥ {threshold_val:.2f}</span>'
                "</div>"
                '<div class="ent-empty">'
                "<strong>Source passages</strong>"
                "Exact verbatim text chunks, page citations, and similarity scores "
                "supporting each answer will appear here."
                "</div>"
            )
        else:
            active_resp = history[min(st.session_state["selected_history_idx"], len(history) - 1)]
            passed_count = sum(1 for s in active_resp["sources"] if s.get("passed_threshold"))
            header_html = (
                '<div class="ent-panel-header">'
                '<span class="ent-panel-title">Retrieved Evidence</span>'
                f'<span class="ent-mono">{passed_count}/{len(active_resp["sources"])} passed · ≥ {threshold_val:.2f}</span>'
                "</div>"
            )
            cards_html = "".join(render_source_card_html(src) for src in active_resp["sources"])
            st.html(header_html + cards_html)


# -----------------------------------------------------------------------------
# TAB 1: Workspace & Sources
# -----------------------------------------------------------------------------
with tab_qa:
    if tab_qa.open:
        if not active_doc:
            st.html(
                '<div class="ent-empty">'
                "<strong>No active document selected</strong>"
                "Upload a PDF in the left control rail or click <b>Sample PDF</b> to load the enterprise handbook."
                "</div>"
            )
        else:
            render_qa_workspace(
                doc=active_doc,
                k_val=top_k,
                threshold_val=similarity_threshold,
                llm_mode=llm_provider,
                api_key_val=openai_api_key,
                theme_mode=active_theme,
            )

# -----------------------------------------------------------------------------
# TAB 2: Chunking Lab (256 / 512 / 1024 tokens x 0-20% overlap)
# -----------------------------------------------------------------------------
with tab_lab:
    if tab_lab.open:
        if not active_doc:
            st.info("Upload or load a PDF in the sidebar to run Chunking Lab comparisons.", icon=":material/upload_file:")
        else:
            with st.container(border=True):
                c1, c2 = st.columns(2)
                with c1:
                    lab_sizes = st.pills(
                        "Chunk sizes (tokens)",
                        options=[256, 512, 1024],
                        default=[256, 512, 1024],
                        selection_mode="multi",
                        format_func=lambda v: f"{v} tokens",
                        key="lab_sizes_pills",
                    )
                with c2:
                    lab_overlaps = st.pills(
                        "Overlap (0–20%)",
                        options=[0, 10, 20],
                        default=[0, 10, 20],
                        selection_mode="multi",
                        format_func=lambda v: f"{v}%",
                        key="lab_overlaps_pills",
                    )

                lab_doc_id = active_doc["doc_id"]
                asked_qs = [
                    item["question"]
                    for item in st.session_state["chat_history_by_doc"].get(lab_doc_id, [])
                ]
                # Deduplicate preserving most-recent order
                unique_asked = list(dict.fromkeys(asked_qs))
                default_lab_qs = (
                    unique_asked[:5]
                    if unique_asked
                    else (
                        active_doc.get("sample_questions")
                        or [
                            "What is covered on page 1?",
                            "What are the key rules, dates, or numbers in this document?",
                        ]
                    )
                )
                ta_key = f"lab_questions_input_{lab_doc_id}"
                if ta_key not in st.session_state:
                    st.session_state[ta_key] = "\n".join(default_lab_qs)

                questions_text = st.text_area(
                    "Evaluation questions (type ANY custom questions — one per line — to compare live across all configs)",
                    height=100,
                    key=ta_key,
                )

                btn_c1, btn_c2 = st.columns([1.6, 1.4], gap="small")
                with btn_c1:
                    run_lab_btn = st.button(
                        "Run chunking comparison",
                        icon=":material/play_arrow:",
                        type="primary",
                        width="stretch",
                        disabled=(not lab_sizes or not lab_overlaps),
                        key="btn_run_lab",
                    )
                with btn_c2:
                    if unique_asked:
                        def _sync_asked_questions(
                            target_key: str = ta_key,
                            qs: list[str] = unique_asked[:5],
                            doc_key: str = lab_doc_id,
                        ) -> None:
                            st.session_state[target_key] = "\n".join(qs)
                            st.session_state["lab_result_by_doc"].pop(doc_key, None)

                        st.button(
                            f"Load my asked questions ({len(unique_asked[:5])})",
                            icon=":material/sync:",
                            width="stretch",
                            key=f"btn_sync_asked_{lab_doc_id}",
                            on_click=_sync_asked_questions,
                            help="Replace the box with the exact questions you asked in Workspace & Sources.",
                        )

            existing_lab = st.session_state["lab_result_by_doc"].get(lab_doc_id)

            # Auto-run Chunking Lab once on first open for the active PDF (~0.8s), or on button click
            if (run_lab_btn or existing_lab is None) and lab_sizes and lab_overlaps:
                q_list = [q.strip() for q in questions_text.splitlines() if q.strip()]
                if q_list:
                    with st.spinner(
                        f"Benchmarking {len(lab_sizes) * len(lab_overlaps)} configurations on '{active_doc['filename']}'..."
                    ):
                        try:
                            st.session_state["lab_result_by_doc"][lab_doc_id] = client.run_chunking_lab(
                                doc_id=lab_doc_id,
                                questions=q_list,
                                chunk_sizes=sorted(lab_sizes),
                                overlap_pcts=sorted(lab_overlaps),
                                top_k=top_k,
                                similarity_threshold=similarity_threshold,
                                embedding_provider=embedding_provider,
                                llm_provider=llm_provider,
                                openai_api_key=openai_api_key or None,
                            )
                        except Exception as exc:
                            st.error(str(exc), icon=":material/error:")

            lab_res = st.session_state["lab_result_by_doc"].get(lab_doc_id)
            if lab_res:
                import plotly.express as px

                st.success(
                    lab_res["recommendation_rationale"],
                    title=f"Recommended configuration for {lab_res['filename']} · {lab_res['recommended_config']}",
                    icon=":material/workspace_premium:",
                )

                best_item = max(lab_res["results"], key=lambda x: x["avg_top_similarity"])
                fastest_item = min(lab_res["results"], key=lambda x: x["avg_query_latency_ms"])
                lk1, lk2, lk3, lk4 = st.columns(4, gap="small")
                lk1.metric(
                    "Recommended",
                    f"{best_item['config']['chunk_size']}t / {best_item['config']['overlap_pct']}%",
                    border=True,
                    height="stretch",
                )
                lk2.metric(
                    "Best top-1 sim",
                    f"{best_item['avg_top_similarity']:.3f}",
                    border=True,
                    height="stretch",
                )
                lk3.metric(
                    "Citation rate",
                    f"{best_item['citation_rate'] * 100:.0f}%",
                    border=True,
                    height="stretch",
                )
                lk4.metric(
                    "Fastest query",
                    f"{fastest_item['avg_query_latency_ms']:.1f} ms",
                    border=True,
                    height="stretch",
                )

                df_lab = pd.DataFrame(
                    [
                        {
                            "Configuration": item["label"],
                            "Size": f"{item['config']['chunk_size']}t",
                            "Chunks": item["total_chunks"],
                            "Avg tokens": item["avg_chunk_tokens"],
                            "Top-1 similarity": item["avg_top_similarity"],
                            "Citation rate": round(item["citation_rate"] * 100, 1),
                            "Latency (ms)": item["avg_query_latency_ms"],
                        }
                        for item in lab_res["results"]
                    ]
                )

                t_col, g_col = st.columns([1.25, 1.0], gap="medium")
                with t_col:
                    st.dataframe(
                        df_lab,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Top-1 similarity": st.column_config.ProgressColumn(
                                "Top-1 similarity", min_value=0.0, max_value=1.0, format="%.3f"
                            ),
                            "Citation rate": st.column_config.ProgressColumn(
                                "Citation rate", min_value=0.0, max_value=100.0, format="%.0f%%"
                            ),
                        },
                        alt="Chunking Lab comparison table across token sizes and overlap percentages.",
                    )
                with g_col:
                    with st.container(border=True):
                        fig_sim = px.bar(
                            df_lab,
                            x="Configuration",
                            y="Top-1 similarity",
                            color="Size",
                            title="Average top-1 similarity by configuration",
                            color_discrete_sequence=get_chart_sequence(active_theme),
                        )
                        style_chart(fig_sim, y_range=[0, 1.05])
                        st.plotly_chart(
                            fig_sim,
                            theme="streamlit",
                            width="stretch",
                            alt="Bar chart comparing average top-1 similarity across chunking configurations.",
                        )

                # Side-by-side horizontal comparison across 256 / 512 / 1024 tokens
                st.markdown("##### Side-by-Side Answer Comparison (256t vs 512t vs 1024t)")
                cmp_q_col, cmp_ov_col = st.columns([2.6, 1.0], vertical_alignment="bottom")
                with cmp_q_col:
                    selected_q = st.selectbox(
                        "Question to compare",
                        options=lab_res["questions"],
                        key=f"lab_question_compare_{lab_doc_id}",
                    )
                avail_overlaps = sorted({item["config"]["overlap_pct"] for item in lab_res["results"]})
                with cmp_ov_col:
                    selected_ov = st.segmented_control(
                        "Overlap",
                        options=avail_overlaps,
                        default=avail_overlaps[min(1, len(avail_overlaps) - 1)],
                        selection_mode="single",
                        format_func=lambda v: f"{v}%",
                        key=f"lab_compare_ov_{lab_doc_id}",
                    )
                    if selected_ov is None:
                        selected_ov = avail_overlaps[0]

                matching_items = sorted(
                    [item for item in lab_res["results"] if item["config"]["overlap_pct"] == selected_ov],
                    key=lambda x: x["config"]["chunk_size"],
                )
                if matching_items:
                    side_cols = st.columns(len(matching_items), gap="medium")
                    for s_col, item in zip(side_cols, matching_items):
                        q_run = next((r for r in item["question_runs"] if r["question"] == selected_q), None)
                        if not q_run:
                            continue
                        with s_col:
                            with st.container(border=True):
                                st.markdown(
                                    f"**{item['config']['chunk_size']} tokens · {selected_ov}% overlap**  \n"
                                    f":green-badge[Sim {q_run['top_similarity']:.3f}] "
                                    f":blue-badge[{item['total_chunks']} chunks] "
                                    f":violet-badge[{q_run['latency_ms']:.0f} ms]"
                                )
                                if q_run["refused"]:
                                    st.warning(q_run["answer"], icon=":material/gpp_maybe:")
                                else:
                                    st.markdown(format_inline_citations(q_run["answer"]))
                                st.caption(f"Top excerpt: {q_run['top_chunk_preview'][:180]}...")

# -----------------------------------------------------------------------------
# TAB 3: Live 20-Question Evaluation (Runs on ANY active uploaded PDF!)
# -----------------------------------------------------------------------------
with tab_eval:
    if tab_eval.open:
        if not active_doc:
            st.info(
                "Upload any PDF in the sidebar (or click **Sample PDF**) to run a live 20-question faithfulness evaluation on it.",
                icon=":material/upload_file:",
            )
        else:
            eval_doc_id = active_doc["doc_id"]
            eval_fname = active_doc["filename"]

            top_l, top_r = st.columns([2.8, 1.0], vertical_alignment="center")
            with top_l:
                st.caption(
                    f"Live 20-question faithfulness & refusal evaluation for **{eval_fname}** "
                    "(in-scope questions generated from this PDF + 5 out-of-scope refusal tests across 9 chunking configs)."
                )
            with top_r:
                run_eval_btn = st.button(
                    "Re-run live 20-Q",
                    icon=":material/play_circle:",
                    type="primary",
                    width="stretch",
                    key=f"btn_run_eval_{eval_doc_id}",
                )

            existing_report = st.session_state["eval_report_by_doc"].get(eval_doc_id)

            # Auto-run live evaluation on first open for the active PDF (~1-2s), or on Re-run click
            if run_eval_btn or existing_report is None:
                if not run_eval_btn and eval_fname == "ApexCloud_Enterprise_Handbook_2026.pdf":
                    try:
                        cached_rep = fetch_latest_eval_cached(st.session_state["backend_url"])
                        if cached_rep and cached_rep.get("filename") == eval_fname:
                            st.session_state["eval_report_by_doc"][eval_doc_id] = cached_rep
                            existing_report = cached_rep
                    except Exception:
                        pass

                if run_eval_btn or existing_report is None:
                    with st.spinner(f"Running live 20-question evaluation on '{eval_fname}' across 9 chunking configs..."):
                        try:
                            fresh = client.run_evaluation(
                                doc_id=eval_doc_id,
                                chunk_sizes=[256, 512, 1024],
                                overlap_pcts=[0, 10, 20],
                                top_k=top_k,
                                similarity_threshold=similarity_threshold,
                                embedding_provider=embedding_provider,
                                llm_provider=llm_provider,
                                openai_api_key=openai_api_key or None,
                            )
                            st.session_state["eval_report_by_doc"][eval_doc_id] = fresh
                            if eval_fname == "ApexCloud_Enterprise_Handbook_2026.pdf":
                                fetch_latest_eval_cached.clear()
                        except Exception as exc:
                            st.error(str(exc), icon=":material/error:")

            eval_rep = st.session_state["eval_report_by_doc"].get(eval_doc_id)
            if eval_rep:
                import plotly.express as px

                best = eval_rep["config_reports"][0]
                in_cnt = best["in_scope_count"]
                oos_cnt = best["out_of_scope_count"]
                tot_cnt = eval_rep["total_questions"]

                st.success(
                    eval_rep["evidence_summary"],
                    title=f"Winning configuration for {eval_rep['filename']} · {eval_rep['best_config_label']}",
                    icon=":material/verified:",
                )

                best_short = f"{eval_rep['best_config']['chunk_size']}t / {eval_rep['best_config']['overlap_pct']}%"
                k1, k2, k3, k4, k5 = st.columns(5, gap="small")
                k1.metric("Best config", best_short, border=True, height="stretch")
                k2.metric("Faithfulness", f"{best['avg_faithfulness_score'] * 100:.1f}%", border=True, height="stretch")
                k3.metric("Page accuracy", f"{best['page_accuracy_rate'] * 100:.1f}%", border=True, height="stretch")
                k4.metric("Refusal accuracy", f"{best['refusal_accuracy_rate'] * 100:.1f}%", border=True, height="stretch")
                k5.metric("Composite", f"{best['composite_score'] * 100:.1f}%", border=True, height="stretch")

                st.markdown(f"##### All {tot_cnt} Evaluated Questions & Answers — `{eval_rep['filename']}`")
                opt_all = f"All ({tot_cnt})"
                opt_in = f"In-scope ({in_cnt})"
                opt_oos = f"Out-of-scope ({oos_cnt})"
                scope_filter = st.segmented_control(
                    "Filter questions",
                    options=[opt_all, opt_in, opt_oos],
                    default=opt_all,
                    selection_mode="single",
                    key=f"eval_scope_filter_{eval_doc_id}",
                    label_visibility="collapsed",
                ) or opt_all

                q_items = best["question_results"]
                if scope_filter.startswith("In-scope"):
                    q_items = [q for q in q_items if q["in_scope"]]
                elif scope_filter.startswith("Out-of-scope"):
                    q_items = [q for q in q_items if not q["in_scope"]]

                df_q = pd.DataFrame(
                    [
                        {
                            "ID": qr["question_id"],
                            "Scope": "In-scope" if qr["in_scope"] else "Out-of-scope",
                            "Question": qr["question"],
                            "Answer": qr["answer"],
                            "Expected": ", ".join(map(str, qr["expected_pages"])) or "Refuse",
                            "Cited": ", ".join(map(str, qr["cited_pages"])) or "—",
                            "Top sim": qr["top_similarity"],
                            "Result": "Pass" if (qr["page_hit"] and qr["refusal_correct"]) else "Miss",
                            "Faithfulness": round(qr["context_faithfulness"] * 100, 1),
                        }
                        for qr in q_items
                    ]
                )
                st.dataframe(
                    df_q,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Question": st.column_config.TextColumn("Question", width="large"),
                        "Answer": st.column_config.TextColumn("Grounded Answer", width="large"),
                        "Top sim": st.column_config.NumberColumn("Top sim", format="%.3f"),
                        "Faithfulness": st.column_config.ProgressColumn(
                            "Faithfulness", min_value=0.0, max_value=100.0, format="%.0f%%"
                        ),
                    },
                    alt=f"All {tot_cnt} live evaluated questions and grounded answers for {eval_rep['filename']}.",
                )

                st.markdown("##### Chunking Configuration Leaderboard (9 Configs)")
                df_lb = pd.DataFrame(
                    [
                        {
                            "Rank": rank,
                            "Configuration": cr["label"],
                            "Chunks": cr["total_chunks"],
                            "Composite": round(cr["composite_score"] * 100, 1),
                            "Faithfulness": round(cr["avg_faithfulness_score"] * 100, 1),
                            "Page accuracy": round(cr["page_accuracy_rate"] * 100, 1),
                            "Refusal accuracy": round(cr["refusal_accuracy_rate"] * 100, 1),
                            "Fact recall": round(cr["avg_keyword_recall"] * 100, 1),
                        }
                        for rank, cr in enumerate(eval_rep["config_reports"], start=1)
                    ]
                )

                st.dataframe(
                    df_lb,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Composite": st.column_config.ProgressColumn(
                            "Composite", min_value=0.0, max_value=100.0, format="%.1f%%"
                        ),
                        "Faithfulness": st.column_config.ProgressColumn(
                            "Faithfulness", min_value=0.0, max_value=100.0, format="%.1f%%"
                        ),
                        "Page accuracy": st.column_config.ProgressColumn(
                            "Page accuracy", min_value=0.0, max_value=100.0, format="%.1f%%"
                        ),
                        "Refusal accuracy": st.column_config.ProgressColumn(
                            "Refusal accuracy", min_value=0.0, max_value=100.0, format="%.1f%%"
                        ),
                        "Fact recall": st.column_config.ProgressColumn(
                            "Fact recall", min_value=0.0, max_value=100.0, format="%.1f%%"
                        ),
                    },
                    alt=f"Leaderboard of 9 chunking configurations evaluated on {eval_rep['filename']}.",
                )

                with st.container(border=True):
                    fig_eval = px.bar(
                        df_lb,
                        x="Configuration",
                        y=["Composite", "Faithfulness", "Page accuracy", "Refusal accuracy"],
                        barmode="group",
                        title=f"Evaluation metrics across chunking configurations — {eval_rep['filename']} (%)",
                        color_discrete_sequence=get_chart_sequence(active_theme),
                    )
                    style_chart(fig_eval, y_range=[0, 108])
                    st.plotly_chart(
                        fig_eval,
                        theme="streamlit",
                        width="stretch",
                        alt=f"Grouped bar chart comparing evaluation metrics across 9 chunking configurations for {eval_rep['filename']}.",
                    )
