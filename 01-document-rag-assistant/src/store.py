"""SQLite persistence for documents, chunks, and query telemetry."""

from pathlib import Path
import sqlite3
from typing import Any

from .chunker import TextChunk


class DocumentStore:
    """Lightweight SQLite metadata and chunk store."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_hash TEXT UNIQUE NOT NULL,
                    file_type TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    top_score REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def has_hash(self, file_hash: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE file_hash = ?", (file_hash,)).fetchone()
            return dict(row) if row else None

    def save_document(
        self,
        doc_id: str,
        filename: str,
        file_hash: str,
        file_type: str,
        page_count: int,
        chunks: list[TextChunk],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (doc_id, filename, file_hash, file_type, page_count, chunk_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, filename, file_hash, file_type, page_count, len(chunks)),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks
                (chunk_id, doc_id, filename, page_number, chunk_index, text, word_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.filename,
                        c.page_number,
                        c.chunk_index,
                        c.text,
                        c.word_count,
                    )
                    for c in chunks
                ],
            )

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, filename, file_type, page_count, chunk_count, created_at FROM documents ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def load_all_chunks(self) -> list[TextChunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, filename, page_number, chunk_index, text, word_count FROM chunks ORDER BY doc_id, chunk_index"
            ).fetchall()
            return [
                TextChunk(
                    chunk_id=r["chunk_id"],
                    doc_id=r["doc_id"],
                    filename=r["filename"],
                    page_number=r["page_number"],
                    chunk_index=r["chunk_index"],
                    text=r["text"],
                    word_count=r["word_count"],
                )
                for r in rows
            ]

    def log_query(self, query: str, mode: str, latency_ms: float, top_score: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO query_logs (query, mode, latency_ms, top_score) VALUES (?, ?, ?, ?)",
                (query, mode, latency_ms, top_score),
            )
