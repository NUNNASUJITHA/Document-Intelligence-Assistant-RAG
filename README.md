# Document Intelligence Assistant — RAG (Use Case 03)

An end-to-end Retrieval-Augmented Generation (RAG) product built with a clean three-layer architecture (**AI Layer**, **FastAPI Backend Layer**, and **Streamlit Frontend Layer**) for querying enterprise PDFs (HR policies, insurance documents, audit reports, product manuals) with inline page citations, similarity-threshold refusal, a Chunking Lab, and a 20-question Gold Set Faithfulness Benchmark.

---

## Architecture (3-Layer Design)

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  FRONTEND LAYER (Streamlit Pastel UI — frontend/ & .streamlit/)          │
│  • Tab 1: Ask & Source Panel (Grounded Q&A, [Page X] badges, verbatim    │
│           retrieved passages, and similarity-threshold refusal alerts)   │
│  • Tab 2: Chunking Lab (256 / 512 / 1024 tokens × 0–20% overlap)         │
│  • Tab 3: 20-Question Evaluation (Faithfulness & winning config proof)   │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │ HTTP / JSON (httpx)
┌──────────────────────────────────▼───────────────────────────────────────┐
│  BACKEND LAYER (FastAPI — backend/)                                      │
│  • GET  /health                                                          │
│  • POST /api/documents/upload | /load-sample | GET | DELETE              │
│  • POST /api/query (top-k retrieval, threshold refusal, inline cites)    │
│  • POST /api/lab/compare (256/512/1024 × 0–20% chunking benchmark)       │
│  • GET  /api/evaluation/gold-set | /latest | POST /api/evaluation/run    │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │ Python Service Calls
┌──────────────────────────────────▼───────────────────────────────────────┐
│  AI LAYER (ai_layer/)                                                    │
│  • parser.py       — PyMuPDF structure-aware PDF parser (pages/headings) │
│  • chunker.py      — LangChain RecursiveCharacterTextSplitter + tiktoken │
│  • embeddings.py   — HuggingFace (all-MiniLM-L6-v2) & OpenAI embeddings  │
│  • vector_store.py — LangChain FAISS IndexFlatIP + hybrid ID/page lookup │
│  • generator.py    — Grounded generation (OpenAI ChatOpenAI / Local)     │
│  • rag_pipeline.py — End-to-end RAG orchestrator + refusal gate          │
│  • chunking_lab.py — 256 / 512 / 1024 tokens × 0–20% overlap comparator  │
│  • evaluator.py    — 20-Question Gold Set faithfulness & evidence report │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology |
|---|---|
| **PDF Parsing** | PyMuPDF (`pymupdf`) with heading detection and paragraph unwrapping |
| **Chunking** | LangChain `RecursiveCharacterTextSplitter` + `tiktoken` (`cl100k_base`) |
| **Embeddings** | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`, local default) or OpenAI (`text-embedding-3-small`) |
| **Vector Index** | FAISS (`faiss-cpu`) via LangChain `FAISS` (`IndexFlatIP` cosine similarity + hybrid exact-ID/page support) |
| **Orchestration** | LangChain (`ChatOpenAI` when funded `OPENAI_API_KEY` is configured + deterministic zero-hallucination local fallback) |
| **Backend API** | FastAPI + Uvicorn + Pydantic v2 |
| **Frontend UI** | Streamlit (pastel theme in `.streamlit/config.toml`) + Plotly + Pandas |

---

## Project Structure

```text
Document Intelligence Assistant-RAG/
├── .streamlit/config.toml          # Pastel executive UI theme & minimal toolbar
├── ai_layer/                       # Core RAG engine (PyMuPDF, LangChain, FAISS, Lab, Evaluator)
├── backend/                        # FastAPI REST API & document service
├── frontend/                       # Streamlit 3-tab UI & API client
├── data/
│   ├── gold_set.json               # 20-question gold set (15 in-scope + 5 out-of-scope)
│   ├── sample_docs/                # 4 enterprise test PDFs (HR, Insurance, Audit, Product Manual)
│   ├── reports/                    # Saved 20-question faithfulness evidence (JSON + Markdown)
│   ├── uploads/                    # Runtime uploaded PDFs
│   └── indexes/                    # Persisted FAISS vector indexes
├── scripts/run_gold_eval.py        # CLI runner for the 20-question faithfulness benchmark
├── tests/test_rag_pipeline.py      # Automated pytest suite (7 end-to-end tests)
├── .env.example                    # Environment configuration template
├── requirements.txt                # Locked Python dependencies
└── start_app.ps1                   # One-command launcher for FastAPI + Streamlit
```

---

## Quick Start (VS Code / Windows PowerShell)

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Run Backend + Frontend
```powershell
.\start_app.ps1
```
- **Streamlit UI:** http://127.0.0.1:8501
- **FastAPI Swagger Docs:** http://127.0.0.1:8000/docs

### 3. Run Tests & 20-Question Benchmark
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rag_pipeline.py -v
.\.venv\Scripts\python.exe scripts/run_gold_eval.py
```

---

## Proof It Works — 20-Question Gold Set Evidence

Evaluated on `data/sample_docs/ApexCloud_Enterprise_Handbook_2026.pdf` using `data/gold_set.json` (15 in-scope + 5 out-of-scope questions, `top_k=4`, `similarity_threshold=0.35`):

| Rank | Chunking Config | Chunks | Composite | Faithfulness | Page Accuracy | Citation Compliance | Out-of-Scope Refusal | Fact Recall | False Refusals |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **512t / 0% overlap** | 12 | **97.2%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **87.8%** | **0.0%** |
| 2–3 | 512t / 10–20% overlap | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 4–6 | 1024t / 0–20% overlap | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 7–9 | 256t / 0–20% overlap | 29 | 96.5% | 100.0% | 100.0% | 100.0% | 100.0% | 84.4% | 0.0% |

Full per-question evidence is stored in `data/reports/gold_set_evidence_report.md` and `data/reports/latest_gold_eval.json`.
