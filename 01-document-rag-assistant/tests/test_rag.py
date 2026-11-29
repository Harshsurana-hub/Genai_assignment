"""Unit and API tests for IntelliDoc Hybrid RAG Assistant."""

from pathlib import Path
from fastapi.testclient import TestClient

from src.api import app
from src.chunker import chunk_document
from src.evaluator import compute_metrics
from src.ingestion import ExtractedDocument, PageText, ingest_file
from src.retrieval import HybridRetriever


def test_sentence_window_chunker():
    doc = ExtractedDocument(
        doc_id="doc_test1",
        filename="sample.txt",
        file_hash="abc123",
        file_type="txt",
        pages=[
            PageText(
                page_number=1,
                text=(
                    "Influenza causes sudden high fever and dry cough. "
                    "Patients often experience severe body aches and chills. "
                    "Rest and hydration are standard supportive measures. "
                    "Seek emergency care for difficulty breathing."
                ),
            )
        ],
    )
    chunks = chunk_document(doc, max_words=18, overlap_sentences=1)
    assert len(chunks) >= 2
    assert all(c.page_number == 1 for c in chunks)


def test_hybrid_retriever_and_metrics():
    doc = ExtractedDocument(
        doc_id="doc_med",
        filename="med.txt",
        file_hash="def456",
        file_type="txt",
        pages=[
            PageText(1, "Influenza presents with high fever, sudden body aches, chills, and dry cough."),
            PageText(2, "Acute sinusitis involves inflammation of the paranasal sinus cavities."),
            PageText(3, "Anaphylaxis warning signs include swelling of lips and tongue requiring emergency care."),
            PageText(4, "Shortness of breath or dyspnea may indicate asthma or a panic attack."),
        ],
    )
    chunks = chunk_document(doc, max_words=50, overlap_sentences=0)
    retriever = HybridRetriever(svd_dim=3)
    retriever.build_index(chunks)

    hits = retriever.search("swelling of lips tongue emergency", top_k=2, mode="hybrid")
    assert len(hits) == 2
    assert "swelling" in hits[0].chunk.text.lower()

    metrics = compute_metrics(retriever, k=3, mode="hybrid")
    assert metrics["num_queries"] == 5
    assert metrics["mrr"] > 0.0


def test_api_health_and_query():
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["chunks_indexed"] > 0

    q_resp = client.post("/api/query", json={"query": "high fever and dry cough", "top_k": 3})
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["grounded"] is True
    assert len(q_data["citations"]) > 0


def test_sample_pdf_ingestion():
    pdf = Path(__file__).resolve().parent.parent / "data" / "Comprehensive Guide to Common Illnesses & Symptom Reference.pdf"
    if pdf.exists():
        extracted = ingest_file(pdf)
        assert len(extracted.pages) > 0
