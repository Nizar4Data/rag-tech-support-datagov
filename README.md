# Adaptive RAG for Tier-2 SaaS & Python Technical Support (`rag-tech-support-datagov` v2.0.0)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org)
[![Version: 2.0.0](https://img.shields.io/badge/version-2.0.0-brightgreen.svg)](#)
[![Architecture: Adaptive RAG](https://img.shields.io/badge/Architecture-Adaptive%20RAG-teal.svg)](#1-adaptive-rag-architecture)
[![Vector Space: Cosine](https://img.shields.io/badge/ChromaDB-Cosine%20Space-orange.svg)](#3-audit-remediation-summary-p0--p1--p2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/github/1469349848.svg)](https://doi.org/10.5281/zenodo.24668750)



## Overview

**`rag-tech-support-datagov` v2.0.0** is an advanced, evaluation-driven **Adaptive Retrieval-Augmented Generation (Adaptive RAG)** system engineered for high-precision **Tier-2 Technical Support** on **Data.gov CKAN Action APIs**, **DCAT-US 3.0** metadata integrations, and **Python HTTP client troubleshooting**.

Following a formal scientific and security audit of the initial v1 prototype (scored 2.1/5), the codebase has been completely refactored into a modular five-stage pipeline featuring complexity-aware query routing, Hybrid Retrieval (**Dense Cosine + Sparse BM25** fused with **Reciprocal Rank Fusion**), parallel **Multi-Query & HyDE** expansion, **Cross-Encoder Top-5 re-ranking** with **CRAG abstention**, **XML-escaped generation**, **Self-RAG verification**, and lock-safe **Tier-3 escalation**.

---

## 1. Adaptive RAG Architecture

```text
User Query (+ Bounded History: last 2 * MAX_HISTORY_TURNS messages)
   │
   ▼
[Step 0: QueryRouter (gemini-2.5-flash, temperature=0.0, JSON schema)]
   │
   ├──► OUT_OF_SCOPE ──────────────────────────────────────────────────────► escalate_ticket()
   │                                                                         (fcntl.flock JSONL)
   ├──► SIMPLE ──► HybridRetriever.retrieve_simple()
   │                 └─► Parallel [Dense Cosine + BM25Okapi] ─► RRF (k=60) ──┐
   │                                                                         ▼
   └──► COMPLEX ─► HybridRetriever.retrieve_complex()               [Step 3: CrossEncoderReranker]
                     ├─► Parallel [Multi-Query (3) + HyDE]           (ms-marco-MiniLM-L-6-v2)
                     └─► Parallel Dense+BM25 across variants         ├─ Sigmoid calibration [0,1]
                         ─► RRF (k=60) ─────────────────────────────►├─ Top-K = 5 (Lost-in-Middle)
                                                                     └─ CRAG Gate (max < tau=0.25)
                                                                           │            │
                                                                 [max < tau]            [max >= tau]
                                                                     │                  ▼
                                                                     │      [Step 4: GroundedGenerator]
                                                                     │       ├─ Escape XML (&, <, >)
                                                                     │       ├─ Strict [Source: <section>]
                                                                     │       └─ Self-RAG Verifier (JSON)
                                                                     │             │            │
                                                                     │    [unverified]      [verified]
                                                                     ▼             ▼            ▼
                                                              escalate_ticket() ◄──┘    Verified English
                                                              (fcntl.flock JSONL)         Resolution
```

---

## 2. Repository Structure

```text
rag-tech-support-datagov/
├── data/
│   └── datagov_api_guide.md          # Grounded Data.gov CKAN (package_show, package_search) & DCAT-US 3.0 guide
├── src/
│   ├── __init__.py                   # Package initialization (v2.0.0)
│   ├── config.py                     # Centralized Settings (RRF_K=60, TOP_K=5, ABSTENTION_THRESHOLD=0.25)
│   ├── chunker.py                    # Hierarchical Markdown chunker protecting code blocks & overlap < chunk_size
│   ├── ingestion.py                  # ChromaDB (hnsw:space=cosine) + persistent BM25Okapi JSON index
│   ├── router.py                     # Agent 0: Adaptive-RAG complexity & scope router (SIMPLE/COMPLEX/OUT_OF_SCOPE)
│   ├── retriever.py                  # Hybrid Dense+BM25+RRF engine with parallel Multi-Query & HyDE expansion
│   ├── reranker.py                   # Cross-Encoder reranker with sigmoid calibration, Top-5 cap & CRAG gate
│   ├── generator.py                  # XML-escaped <context> builder, citation enforcement & Self-RAG verifier
│   ├── tools.py                      # Thread- and process-safe JSONL ticket escalation (fcntl.flock + fsync)
│   └── pipeline.py                   # End-to-end AdaptiveRAGPipeline orchestrator
├── evaluation/
│   ├── test_dataset.json             # 10-case benchmark (4 SIMPLE, 4 COMPLEX, 2 OUT_OF_SCOPE)
│   └── benchmark.py                  # Decoupled IR (Recall@5, MRR, NDCG@5) + Generation/Safety evaluation
├── tests/
│   └── test_audit_fixes.py           # 100% offline pytest suite verifying all P0/P1 audit fixes
├── app.py                            # Modernized Streamlit UI (bounded history, trace panel, API key guard)
├── requirements.txt                  # Strictly pinned Python dependencies
└── README.md                         # Project architecture, audit matrix, usage guide & references
```

---

## 3. Audit Remediation Summary (P0 / P1 / P2)

| Severity | Initial Audit Finding (v1) | Implemented Fix (v2.0.0) | Module(s) |
| :--- | :--- | :--- | :--- |
| **P0** | Inference crash (`AttributeError` on `embeddings.values` and nested Chroma lists) | Safe extraction via `embeddings[0].values` and unpacking of `ids[0]`, `documents[0]`, `metadatas[0]` | `src/ingestion.py`, `src/retriever.py` |
| **P0** | ChromaDB defaulted to L2 Euclidean distance | Explicit `metadata={"hnsw:space": "cosine"}` on collection creation | `src/ingestion.py` |
| **P0** | `TEST-03` required `package_show`, missing from guide | Enriched corpus with `package_show`, `package_search`, `HTTP 404`, and DCAT-US 3.0 examples | `data/datagov_api_guide.md`, `evaluation/test_dataset.json` |
| **P0** | Unpinned dependencies breaking reproducibility | Strictly pinned versions across all libraries | `requirements.txt` |
| **P1** | Fixed 1000-char chunker broke technical tokens & risked infinite loop (`overlap >= chunk_size`) | Hierarchical Markdown chunking by `#`/`##`/`###`, fenced code protection, and `ValueError` guard | `src/chunker.py` |
| **P1** | Dense-only naive retrieval missed exact API identifiers | Hybrid Dense Cosine + BM25Okapi fused via RRF (`k=60`) + parallel Multi-Query & HyDE | `src/retriever.py` |
| **P1** | No Cross-Encoder reranking or abstention policy | `ms-marco-MiniLM-L-6-v2` Cross-Encoder, Top-5 cap, and CRAG threshold `tau=0.25` | `src/reranker.py` |
| **P1** | XML prompt injection via `</context>` & JSONL race conditions | Strict `&`, `<`, `>` XML escaping, Self-RAG verifier, and `fcntl.flock` + `os.fsync` | `src/generator.py`, `src/tools.py` |
| **P2** | Coupled naive evaluation & unbounded UI chat history | Decoupled IR (`Recall@5`, `MRR`, `NDCG@5`) vs Generation metrics + bounded Streamlit UI | `evaluation/benchmark.py`, `app.py` |

---

## 4. Quickstart & Verification Guide

### Prerequisites
- Python `3.10+`
- Google AI Studio API key (`GEMINI_API_KEY`) for live indexing, inference, and benchmarking

### Step 1: Install Pinned Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Offline Audit Verification Tests (No API Key Required)
Verify all P0/P1 fixes locally with mocked embeddings and Cross-Encoder scoring:
```bash
pytest -v tests/test_audit_fixes.py
```

### Step 3: Set Your API Key & Index the Knowledge Base
```bash
export GEMINI_API_KEY="your_google_ai_studio_api_key"
python -m src.ingestion
```

### Step 4: Run the Academic Benchmark (IR + Generation + Safety)
Evaluates all 10 cases in `evaluation/test_dataset.json` and writes `evaluation/benchmark_report.json`:
```bash
python evaluation/benchmark.py
```

### Step 5: Launch the Streamlit Support Interface
```bash
streamlit run app.py
```

---

## 5. Scientific References

1. **Adaptive-RAG**: Jeong, S., Baek, J., Cho, S., Hwang, S. J., & Park, J. C. (2024). *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*. **NAACL 2024**.
2. **HyDE**: Gao, L., Ma, X., Lin, J., & Callan, J. (2023). *Precise Zero-Shot Dense Retrieval without Relevance Labels*. **ACL 2023**.
3. **Reciprocal Rank Fusion (RRF)**: Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. **SIGIR 2009**.
4. **Cross-Encoder Re-ranking**: Nogueira, R., & Cho, K. (2019). *Passage Re-ranking with BERT*. arXiv:1901.04085.
5. **Lost in the Middle**: Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). *Lost in the Middle: How Language Models Use Long Contexts*. **TACL 2024**.
6. **CRAG**: Yan, S.-Q., Gu, J.-C., Zhu, Y., & Ling, Z.-H. (2024). *Corrective Retrieval Augmented Generation*. arXiv:2401.15884.
7. **Self-RAG**: Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. **ICLR 2024**.

---

## 6. Citation

```bibtex
@misc{Nizar4Data2026rag,
  author       = {EL KHOU, Mohamed Nizar},
  title        = {Adaptive RAG for Tier-2 SaaS and Python Technical Support Using Standardized Federal Open Data},
  year         = {2026},
  version      = {2.0.0},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  doi          = {10.5281/zenodo.24668752},
  url          = {https://github.com}
}

```
