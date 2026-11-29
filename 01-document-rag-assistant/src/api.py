"""FastAPI application for MediQuery / IntelliDoc Hybrid RAG."""

from pathlib import Path
import time
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunker import chunk_document
from .config import settings
from .evaluator import compute_metrics
from .generator import generate_answer
from .ingestion import ScannedPDFError, UnsupportedFormatError, ingest_file
from .retrieval import HybridRetriever
from .store import DocumentStore

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"

settings.ensure_dirs()
store = DocumentStore(settings.storage_dir / "rag.db")
retriever = HybridRetriever()


def _reload_index() -> None:
    chunks = store.load_all_chunks()
    retriever.build_index(chunks)


def _seed_sample_document() -> None:
    if store.list_documents():
        return
    if DATA_DIR.exists():
        for pdf_file in DATA_DIR.glob("*.pdf"):
            try:
                extracted = ingest_file(pdf_file)
                chunks = chunk_document(
                    extracted,
                    max_words=settings.chunk_max_words,
                    overlap_sentences=settings.chunk_overlap_sentences,
                )
                store.save_document(
                    doc_id=extracted.doc_id,
                    filename=extracted.filename,
                    file_hash=extracted.file_hash,
                    file_type=extracted.file_type,
                    page_count=len(extracted.pages),
                    chunks=chunks,
                )
            except Exception:
                pass


_seed_sample_document()
_reload_index()

app = FastAPI(
    title="IntelliDoc Hybrid RAG API",
    description="TF-IDF + LSA Semantic Search with Distribution-Based Score Fusion",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=15)
    mode: Literal["hybrid", "lexical", "semantic"] = "hybrid"
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)


@app.get("/")
def index():
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return {"status": "ok", "message": "IntelliDoc API running. Visit /docs."}


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "documents": len(store.list_documents()),
        "chunks_indexed": len(retriever.chunks),
        "llm_configured": bool(settings.gemini_api_key),
    }


@app.get("/api/documents")
def list_documents():
    return {"documents": store.list_documents()}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    dest = settings.storage_dir / "uploads" / Path(file.filename).name
    content = await file.read()
    dest.write_bytes(content)

    try:
        extracted = ingest_file(dest)
    except (ScannedPDFError, UnsupportedFormatError) as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    existing = store.has_hash(extracted.file_hash)
    if existing:
        return {"status": "duplicate", "document": existing}

    chunks = chunk_document(
        extracted,
        max_words=settings.chunk_max_words,
        overlap_sentences=settings.chunk_overlap_sentences,
    )
    store.save_document(
        doc_id=extracted.doc_id,
        filename=extracted.filename,
        file_hash=extracted.file_hash,
        file_type=extracted.file_type,
        page_count=len(extracted.pages),
        chunks=chunks,
    )
    _reload_index()
    return {
        "status": "indexed",
        "doc_id": extracted.doc_id,
        "filename": extracted.filename,
        "pages": len(extracted.pages),
        "chunks": len(chunks),
    }


@app.delete("/api/documents/{doc_id}")
def remove_document(doc_id: str):
    deleted = store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    _reload_index()
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/query")
def query_documents(req: QueryRequest):
    t0 = time.perf_counter()
    hits = retriever.search(req.query, top_k=req.top_k, mode=req.mode, alpha=req.alpha)
    generated = generate_answer(req.query, hits)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    top_score = hits[0].fused_score if hits else 0.0
    store.log_query(req.query, req.mode, latency_ms, top_score)

    return {
        "query": req.query,
        "mode": req.mode,
        "latency_ms": latency_ms,
        "answer": generated.answer,
        "grounded": generated.grounded,
        "generator_mode": generated.mode_used,
        "citations": generated.citations,
    }


@app.get("/api/evaluate")
def evaluate_retrieval(k: int = 5):
    return {
        "hybrid": compute_metrics(retriever, k=k, mode="hybrid"),
        "lexical": compute_metrics(retriever, k=k, mode="lexical"),
        "semantic": compute_metrics(retriever, k=k, mode="semantic"),
    }
