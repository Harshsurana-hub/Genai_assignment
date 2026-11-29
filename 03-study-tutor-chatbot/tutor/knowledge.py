"""TF-IDF knowledge base for study PDFs."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class StudyChunk:
    source: str
    page: int
    text: str


class StudyKnowledgeBase:
    """In-memory TF-IDF retriever for study materials."""

    def __init__(self):
        self.chunks: list[StudyChunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None

    def ingest_pdf(self, pdf_path: Path, chunk_words: int = 140) -> int:
        if not pdf_path.exists():
            return 0
        reader = PdfReader(str(pdf_path))
        new_chunks: list[StudyChunk] = []
        for page_num, page in enumerate(reader.pages, start=1):
            raw = re.sub(r"\s+", " ", (page.extract_text() or "")).strip()
            if not raw:
                continue
            words = raw.split()
            for i in range(0, len(words), chunk_words):
                segment = " ".join(words[i : i + chunk_words])
                if segment:
                    new_chunks.append(StudyChunk(source=pdf_path.name, page=page_num, text=segment))

        self.chunks.extend(new_chunks)
        self._rebuild()
        return len(new_chunks)

    def _rebuild(self) -> None:
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def search(self, query: str, top_k: int = 3) -> list[StudyChunk]:
        if not self.chunks or self.vectorizer is None or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ q_vec.T).toarray().ravel()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[int(i)] for i in top_idx if scores[i] > 0.01]
