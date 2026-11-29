"""Tests for StudySpark Quick Tutor."""

from pathlib import Path
from fastapi.testclient import TestClient

from tutor.engine import QuickTutorEngine
from tutor.knowledge import StudyChunk, StudyKnowledgeBase
from tutor.memory import SessionMemoryStore
from tutor.server import app


def test_memory_and_card_output(tmp_path: Path):
    kb = StudyKnowledgeBase()
    kb.chunks = [
        StudyChunk("notes.pdf", 1, "A binary search tree stores left children smaller than the parent node."),
        StudyChunk("notes.pdf", 2, "Arrays offer O(1) random access while linked lists offer O(1) insertion."),
    ]
    kb._rebuild()

    mem = SessionMemoryStore(tmp_path / "mem.db", max_turns=4)
    engine = QuickTutorEngine(kb=kb, memory=mem)

    r1 = engine.ask("What is a binary search tree?", session_id="s1")
    assert r1.format == "oneliner"
    assert "binary search tree" in r1.answer.lower()

    r2 = engine.ask("Compare array vs linked list", session_id="s1")
    assert r2.format == "card"
    assert r2.card is not None
    assert len(mem.get_recent("s1")) == 4


def test_fastapi_endpoints():
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ask = client.post("/api/ask", json={"question": "List key points of binary search", "session_id": "test_api"})
    assert ask.status_code == 200
    body = ask.json()
    assert body["format"] == "card"
