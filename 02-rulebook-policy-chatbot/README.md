# PolicyGuard — Employee Handbook & Rulebook Chatbot

A grounded workplace policy Q&A assistant that ingests an Employee Handbook PDF, cleans formatting artifacts, indexes section-aware policy clauses, and answers employee questions strictly from the handbook.

## Architecture & Methods

- **PDF Extraction & Cleaning**: `pypdf` with hyphenated line-break healing, footer removal, and section-heading detection (`policy_bot/loader.py`).
- **Section-Aware Chunker**: Groups paragraphs under detected policy headings with configurable word overlap (`policy_bot/chunker.py`).
- **BM25Okapi + MMR Reranking**: `rank-bm25` retrieval combined with Maximal Marginal Relevance (MMR) diversity reranking to avoid redundant clauses (`policy_bot/indexer.py`).
- **Strict Grounding**: Google Gemini (`google-genai`) with compliance-only prompting and deterministic extractive clause fallback when `GEMINI_API_KEY` is unset (`policy_bot/responder.py`).
- **Dual Interfaces**: Interactive CLI (`cli.py`) and Streamlit chat UI (`streamlit_app.py`).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run CLI (one-shot or interactive)
python cli.py "What are the rules regarding employee attendance?"

# Or launch the Streamlit web app
streamlit run streamlit_app.py
```

Run tests:

```bash
pytest -v
```
