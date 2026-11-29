"""Sentence-window chunker preserving page numbers and sentence boundaries."""

from dataclasses import dataclass
import hashlib
import re

from .ingestion import ExtractedDocument


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class TextChunk:
    """A retrievable chunk of text with provenance metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    word_count: int


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting paragraph breaks."""
    sentences: list[str] = []
    for paragraph in text.split("\n\n"):
        para = paragraph.strip()
        if not para:
            continue
        parts = SENTENCE_SPLIT_RE.split(para)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def chunk_document(
    document: ExtractedDocument,
    max_words: int = 220,
    overlap_sentences: int = 2,
) -> list[TextChunk]:
    """Group sentences into overlapping word-bounded windows."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative")

    chunks: list[TextChunk] = []
    global_idx = 0

    for page in document.pages:
        sentences = split_sentences(page.text)
        if not sentences:
            continue

        start = 0
        while start < len(sentences):
            window: list[str] = []
            words = 0
            end = start

            while end < len(sentences):
                sent_words = len(sentences[end].split())
                if window and words + sent_words > max_words:
                    break
                window.append(sentences[end])
                words += sent_words
                end += 1

            chunk_text = " ".join(window).strip()
            digest = hashlib.sha1(f"{document.doc_id}:{global_idx}:{chunk_text}".encode()).hexdigest()[:8]
            chunks.append(
                TextChunk(
                    chunk_id=f"{document.doc_id}_c{global_idx}_{digest}",
                    doc_id=document.doc_id,
                    filename=document.filename,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    text=chunk_text,
                    word_count=len(chunk_text.split()),
                )
            )
            global_idx += 1

            if end >= len(sentences):
                break
            next_start = max(start + 1, end - overlap_sentences)
            start = next_start

    return chunks
