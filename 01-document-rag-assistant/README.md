# IntelliDoc — Hybrid Document Research & RAG Assistant

A modular Retrieval-Augmented Generation (RAG) web application and REST API for multi-format document research (`PDF`, `DOCX`, `TXT`, `MD`) with hybrid retrieval, citation grounding, hallucination controls, and IR evaluation benchmarks.

## Architecture & Methods

- **Document Parsing**: `pypdf` (with page-number preservation and scanned-PDF detection), `python-docx`, and UTF-8/Latin-1 text decoding.
- **Sentence-Window Chunking**: Abbreviation-aware sentence segmentation grouped into word-bounded overlapping windows.
- **Dual Retrieval Engine**:
  - **Lexical**: Sublinear TF-IDF with unigrams & bigrams (`scikit-learn`).
  - **Semantic**: Latent Semantic Analysis (`TruncatedSVD`) dense projections with L2-normalized cosine similarity.
  - **Fusion**: Distribution-Based Score Fusion (DBSF) via min-max normalized convex combination (`α * semantic + (1 - α) * lexical`).
- **Grounded Generation**: Google Gemini (`google-genai`) with `[Source N]` inline citations, insufficient-context guardrails, and deterministic extractive fallback when `GEMINI_API_KEY` is unset.
- **Evaluation Suite**: Precision@K, Recall@K, MRR, and NDCG@K across Hybrid, Lexical, and Semantic modes.
- **Web UI**: FastAPI backend serving a dark-mode single-page HTML/CSS/JS research workspace.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run the FastAPI server & Web UI
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser, or run tests with:

```bash
pytest -v
```
