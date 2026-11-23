# Grounded Agentic RAG for Tier-2 SaaS & Python Technical Support Using Standardized Federal Open Data

[![Python 3.10+](https://shields.io)](https://python.org)
[![Model: Gemini 4 Hydrogen](https://shields.io)](https://google.com)
[![Vector Store: ChromaDB](https://shields.io)](https://trychroma.com)
[![Data Standard: DCAT-US 3.0](https://shields.io)](https://data.gov)
[![License: MIT](https://shields.io)](LICENSE)

## Abstract

Large Language Models (LLMs) deployed in automated technical support frequently suffer from stochastic hallucinations, unverified code generation, and out-of-scope speculation. This repository presents an academic reference implementation of a **Tier-2 Technical Support Agent** specialized in **Software-as-a-Service (SaaS) REST APIs** and **Python troubleshooting**. To enforce strict factual grounding and reproducibility, the system combines **Retrieval-Augmented Generation (RAG)** over standardized U.S. Federal Open Data repositories ([Data.gov](https://data.gov)) with deterministic **Function Calling** for automated Tier-3 human escalation. Powered by **Gemini 4 Hydrogen** and **Gemini Embedding 2**, the architecture guarantees source-attributed English resolutions while safely abstaining and logging structured incident tickets when queries exceed the verified knowledge boundary.

---

## 1. Research Objectives & Contributions

1. **Zero-Hallucination Grounding**: Constraining LLM generation strictly to retrieved technical documentation chunks (`<context>`) with mandatory file-level provenance attribution (`[Source: exact_filename]`).
2. **Standardized & Reproducible Corpus**: Utilizing publicly auditable software documentation and API specifications governed by the **DCAT-US 3.0** metadata schema and the **SHARE IT Act** open-source repositories on Data.gov.
3. **Autonomous Tier-3 Escalation (Agentic Workflow)**: Implementing deterministic tool execution (`escalate_to_tier3`) to transition unresolved or out-of-domain queries into structured JSONL incident tickets rather than generating speculative fixes.
4. **Cross-Lingual Query Normalization**: Enforcing standardized technical English outputs regardless of the user's input language to preserve semantic alignment with official documentation.

---

## 2. System Architecture

The pipeline operates across three decoupled layers: **Offline Document Ingestion**, **Semantic Vector Retrieval**, and **Agentic Reasoning & Tool Execution**.

```text
+-----------------------------------------------------------------------+

|                        OFFLINE INGESTION PIPELINE                     |
|  Data.gov Corpus (MD/PDF/TXT) ---> Chunking (1000 chars, 200 overlap) |
|                                         |                             |
|                                         v                             |
|                        gemini-embedding-2 ---> ChromaDB (Persistent)  |
+-----------------------------------------------------------------------+
                                          |
                                          v (Top-K Cosine Similarity)
+-----------------------------------------------------------------------+

|                     ONLINE AGENTIC RAG PIPELINE                       |
|  User Query ---> Retrieve Context ---> Prompt Assembly (<context>)    |
|                                               |                       |
|                                               v                       |
|                                    Gemini 4 Hydrogen (Temp = 0.1)     |
|                                      /                    \           |
|                       [Context Sufficient]        [Context Missing]   |
|                              |                            |           |
|                              v                            v           |
|                 Structured English Resolution     Tool Call:          |
|                 + Exact Source Citation           escalate_to_tier3() |
|                                                           |           |
|                                                           v           |
|                                               escalated_tickets.jsonl |
+-----------------------------------------------------------------------+
```

---

## 3. Dataset & Compliance Standards

To satisfy academic standards for data provenance, licensing transparency, and auditability, the knowledge base is constructed exclusively from public-domain technical resources curated via **Data.gov**:

* **Metadata Standard**: Compliant with **DCAT-US Schema v3.0** (Project Open Data).
* **Primary Sources**:
  * Federal Agency Source Code Repositories (mandated under the *SHARE IT Act*, Public Law 118-187) containing Python SDK guides, `README.md` specifications, and deployment manuals.
  * Data.gov Catalog API & REST integration documentation.
* **Licensing**: U.S. Government Works / Public Domain (`CC0 1.0`), ensuring unrestricted academic redistribution and benchmarking.

---

## 4. Repository Structure

```text
rag-tech-support-datagov/
├── data/
│   └── raw/                    # Standardized Data.gov documentation files (.pdf, .md, .txt)
├── src/
│   ├── __init__.py             # Package initialization
│   ├── ingestion.py            # Text extraction, overlapping chunking, and vector indexing
│   └── agent.py                # ChromaDB retriever, Gemini 4 Hydrogen agent, and Tier-3 tool
├── app.py                      # Interactive Streamlit web interface for live demonstration
├── requirements.txt            # Pinned Python dependencies
├── LICENSE                     # MIT License
└── README.md                   # Academic documentation
```

---

## 5. Installation & Reproducibility

### Prerequisites
* Python `3.10` or higher
* A valid Google AI Studio API key (`GEMINI_API_KEY`)

### Step 1: Clone and Install Dependencies
```bash
git clone https://github.com
cd rag-tech-support-datagov
pip install -r requirements.txt
```

### Step 2: Configure Environment Variable
```bash
export GEMINI_API_KEY="your_google_ai_studio_api_key"
```

### Step 3: Ingest Data.gov Documentation
Place your downloaded Data.gov technical documents (`.md`, `.pdf`, or `.txt`) inside `data/raw/`, then build the local vector index:
```bash
python src/ingestion.py
```

### Step 4: Launch the Support Interface
```bash
streamlit run app.py
```

---

## 6. Evaluation Methodology

To empirically validate the system in a research setting, performance should be assessed across four core metrics using a curated evaluation set of in-domain and out-of-domain queries:

| Metric | Definition | Target Objective |
| :--- | :--- | :--- |
| **Faithfulness (Groundedness)** | Proportion of generated claims strictly supported by retrieved `<context>` chunks. | `> 98%` |
| **Citation Accuracy** | Exact match between cited `[Source: filename]` tags and ground-truth metadata. | `100%` |
| **Safe Abstention Rate** | Percentage of unanswerable/out-of-scope queries triggering `escalate_to_tier3()`. | `> 95%` |
| **False Escalation Rate** | Percentage of answerable in-domain queries unnecessarily escalated to Tier 3. | `< 5%` |

---

## 7. Citation

If you use or extend this codebase in your academic work, please cite it as follows:

```bibtex
@misc{Nizar4Data2026rag,
  author       = {Mohamed Nizar, EL KHOU},
  title        = {Grounded Agentic RAG for Tier-2 SaaS and Python Technical Support Using Standardized Federal Open Data},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished \(= {\url{https://github.com}} \)}
```
