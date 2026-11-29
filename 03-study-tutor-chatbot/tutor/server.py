"""FastAPI backend for StudySpark Quick Tutor."""

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import QuickTutorEngine
from .knowledge import StudyKnowledgeBase
from .memory import SessionMemoryStore

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
DB_PATH = Path(os.getenv("TUTOR_DB", str(BASE_DIR / "storage" / "tutor_sessions.db")))
SAMPLE_PDF = Path(os.getenv("STUDY_PDF", str(BASE_DIR / "data" / "sample.pdf")))

kb = StudyKnowledgeBase()
if SAMPLE_PDF.exists():
    kb.ingest_pdf(SAMPLE_PDF)

memory = SessionMemoryStore(DB_PATH)
engine = QuickTutorEngine(kb=kb, memory=memory)

app = FastAPI(title="StudySpark Quick Tutor API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskPayload(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = Field(default="default")


@app.get("/")
def root():
    index_html = STATIC_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return {"status": "ok", "chunks": len(kb.chunks)}


@app.get("/api/health")
def health():
    return {"status": "ok", "indexed_chunks": len(kb.chunks)}


@app.post("/api/ask")
def ask_tutor(payload: AskPayload):
    reply = engine.ask(payload.question, session_id=payload.session_id)
    return reply.model_dump()


@app.get("/api/sessions/{session_id}")
def get_history(session_id: str):
    return {"session_id": session_id, "messages": memory.get_recent(session_id)}


@app.delete("/api/sessions/{session_id}")
def reset_session(session_id: str):
    memory.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/api/ingest")
async def ingest_study_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    upload_dir = BASE_DIR / "storage" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    added = kb.ingest_pdf(dest)
    return {"filename": dest.name, "chunks_added": added, "total_chunks": len(kb.chunks)}
