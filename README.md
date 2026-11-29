# GenAI Assignment — Three Distinct Chatbot & RAG Architectures

This repository contains three production-structured AI assistant projects built with distinct retrieval, memory, and UI architectures:

1. **[01-document-rag-assistant](./01-document-rag-assistant)** — **IntelliDoc**: Multi-format (`PDF`, `DOCX`, `TXT`, `MD`) hybrid RAG web app using `pypdf` + `python-docx`, sentence-window chunking, **TF-IDF + LSA (`TruncatedSVD`)**, **Distribution-Based Score Fusion (DBSF)**, IR evaluation metrics (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`), and a FastAPI + Vanilla JS dark-mode UI.
2. **[02-rulebook-policy-chatbot](./02-rulebook-policy-chatbot)** — **PolicyGuard**: Workplace Policy & Employee Handbook Q&A assistant using `pypdf` artifact cleaning, section-aware clause chunking, **BM25Okapi + Maximal Marginal Relevance (MMR)** diversity reranking, strict handbook-only grounding, and both CLI + Streamlit interfaces.
3. **[03-study-tutor-chatbot](./03-study-tutor-chatbot)** — **StudySpark**: Ultra-concise AI Quick Tutor delivering 1-line answers or Pydantic-structured study cards (`comparison`, `steps`, `keypoints`, `codefix`) with **SQLite sliding-window session memory**, TF-IDF study-notes RAG, CLI, and a warm Bento-style FastAPI + Vanilla JS UI.

Each project works out-of-the-box with deterministic local/extractive fallbacks and optionally upgrades to live LLM synthesis when `GEMINI_API_KEY` is set in `.env`.
