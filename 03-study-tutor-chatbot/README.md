# StudySpark — AI Quick Tutor

A fast study assistant delivering ultra-concise 1-line answers or structured visual study cards (comparisons, steps, key points, code fixes) with multi-turn session memory and PDF study-notes RAG.

## Architecture & Methods

- **Session Memory**: Custom SQLite-persisted sliding-window conversation store (`tutor/memory.py`).
- **Study Notes RAG**: `pypdf` extraction + `scikit-learn` TF-IDF cosine retrieval (`tutor/knowledge.py`).
- **Structured Card Output**: Pydantic-validated `TutorReply` and `StudyCard` schemas powered by Google Gemini (`google-genai`) with an offline heuristic fallback (`tutor/engine.py`).
- **Interfaces**: FastAPI backend + warm Bento-style HTML/CSS/JS web UI (`tutor/server.py`, `static/`) and an interactive CLI (`tutor_cli.py`).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Launch Web UI & API
uvicorn tutor.server:app --host 127.0.0.1 --port 8001 --reload

# Or use the CLI
python tutor_cli.py "Compare BFS vs DFS"
```

Run tests:

```bash
pytest -v
```
