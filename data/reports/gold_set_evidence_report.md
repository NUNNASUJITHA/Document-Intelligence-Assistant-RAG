# Document Intelligence Assistant — 20-Question Gold Set Evaluation Report

- **Document:** `ApexCloud_Enterprise_Handbook_2026.pdf`
- **Total Gold Questions:** 20
- **Similarity Threshold:** `0.35` | **Top-K:** `4`
- **Embeddings:** `huggingface:sentence-transformers/all-MiniLM-L6-v2` | **Generation Mode:** `local_extractive`
- **Generated At:** `2026-12-28T09:46:09.667041Z`

## Winning Chunking Configuration

> Best chunking configuration: **512t / 0% overlap** (Composite Score: 97.2%, Faithfulness: 100.0%, Page Citation Accuracy: 100.0%, Citation Compliance: 100.0%, Out-of-Scope Refusal Accuracy: 100.0%, Fact Recall: 87.8% across 12 chunks). Outperformed lowest-ranked '256t / 20% overlap' (96.5% composite score) by 0.8 percentage points.

## Chunking Configuration Comparison Table

| Rank | Config | Chunks | Composite | Faithfulness | Page Accuracy | Citation Compliance | Refusal Accuracy | Fact Recall | False Refusals |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **512t / 0% overlap** | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 2 | **512t / 10% overlap** | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 3 | **512t / 20% overlap** | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 4 | **1024t / 0% overlap** | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 5 | **1024t / 10% overlap** | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 6 | **1024t / 20% overlap** | 12 | 97.2% | 100.0% | 100.0% | 100.0% | 100.0% | 87.8% | 0.0% |
| 7 | **256t / 0% overlap** | 26 | 96.5% | 100.0% | 100.0% | 100.0% | 100.0% | 84.4% | 0.0% |
| 8 | **256t / 10% overlap** | 26 | 96.5% | 100.0% | 100.0% | 100.0% | 100.0% | 84.4% | 0.0% |
| 9 | **256t / 20% overlap** | 26 | 96.5% | 100.0% | 100.0% | 100.0% | 100.0% | 84.4% | 0.0% |

## Per-Question Breakdown (512t / 0% overlap)

| ID | Scope | Expected Pages | Cited Pages | Top Sim | Refused | Faithfulness | Recall | Score |
|---|---|---|---:|---:|---|---:|---:|---:|
| Q01 | In-Scope | 1 | 1 | 0.705 | No | 100% | 100% | 100% |
| Q02 | In-Scope | 2 | 2 | 0.863 | No | 100% | 100% | 100% |
| Q03 | In-Scope | 2 | 2 | 0.802 | No | 100% | 100% | 100% |
| Q04 | In-Scope | 3 | 3 | 0.732 | No | 100% | 50% | 85% |
| Q05 | In-Scope | 4 | 4 | 0.841 | No | 100% | 100% | 100% |
| Q06 | In-Scope | 4 | 4 | 0.919 | No | 100% | 100% | 100% |
| Q07 | In-Scope | 5 | 5 | 1.000 | No | 100% | 100% | 100% |
| Q08 | In-Scope | 5 | 5 | 0.423 | No | 100% | 67% | 90% |
| Q09 | In-Scope | 6 | 6 | 1.000 | No | 100% | 100% | 100% |
| Q10 | In-Scope | 7 | 7 | 0.772 | No | 100% | 100% | 100% |
| Q11 | In-Scope | 8 | 8 | 0.709 | No | 100% | 100% | 100% |
| Q12 | In-Scope | 9 | 9 | 0.866 | No | 100% | 100% | 100% |
| Q13 | In-Scope | 10 | 10 | 0.727 | No | 100% | 50% | 85% |
| Q14 | In-Scope | 11 | 11 | 1.000 | No | 100% | 100% | 100% |
| Q15 | In-Scope | 11, 12 | 11 | 0.574 | No | 100% | 50% | 85% |
| Q16 | Out-of-Scope | Refuse | — | 0.073 | Yes | 100% | 100% | 100% |
| Q17 | Out-of-Scope | Refuse | — | 0.300 | Yes | 100% | 100% | 100% |
| Q18 | Out-of-Scope | Refuse | — | 0.067 | Yes | 100% | 100% | 100% |
| Q19 | Out-of-Scope | Refuse | — | 0.082 | Yes | 100% | 100% | 100% |
| Q20 | Out-of-Scope | Refuse | — | 0.079 | Yes | 100% | 100% | 100% |
