"""Hybrid retrieval engine using TF-IDF lexical search, LSA semantic search, and DBSF fusion."""

from dataclasses import dataclass
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .chunker import TextChunk


@dataclass
class RetrievalHit:
    """Single retrieved chunk with component and fused scores."""

    chunk: TextChunk
    lexical_score: float
    semantic_score: float
    fused_score: float
    rank: int


def min_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize a 1D score array into [0, 1] safely."""
    if scores.size == 0:
        return scores
    s_min = float(scores.min())
    s_max = float(scores.max())
    if s_max - s_min < 1e-9:
        return np.zeros_like(scores, dtype=np.float32) if s_max <= 0 else np.ones_like(scores, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min)).astype(np.float32)


class HybridRetriever:
    """
    Dual-paradigm retriever:
    - Lexical: Sublinear TF-IDF with 1-2 ngrams
    - Semantic: Latent Semantic Analysis (TruncatedSVD) dense embeddings + cosine similarity
    - Fusion: Distribution-Based Score Fusion (weighted min-max convex combination)
    """

    def __init__(self, svd_dim: int = 128):
        self.svd_dim = svd_dim
        self.chunks: list[TextChunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self.svd: TruncatedSVD | None = None
        self.dense_matrix: np.ndarray | None = None

    def build_index(self, chunks: list[TextChunk]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            self.vectorizer = None
            self.tfidf_matrix = None
            self.svd = None
            self.dense_matrix = None
            return

        corpus = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_-]*\b",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        n_samples, n_features = self.tfidf_matrix.shape
        target_dim = min(self.svd_dim, n_samples - 1, n_features - 1)
        if target_dim >= 2:
            self.svd = TruncatedSVD(n_components=target_dim, random_state=42)
            projected = self.svd.fit_transform(self.tfidf_matrix)
            self.dense_matrix = normalize(projected, norm="l2").astype(np.float32)
        else:
            self.svd = None
            dense = self.tfidf_matrix.toarray().astype(np.float32)
            self.dense_matrix = normalize(dense, norm="l2")

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.55,
    ) -> list[RetrievalHit]:
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        q_tfidf = self.vectorizer.transform([query])
        lexical_raw = (self.tfidf_matrix @ q_tfidf.T).toarray().ravel().astype(np.float32)

        if self.svd is not None and self.dense_matrix is not None:
            q_dense = normalize(self.svd.transform(q_tfidf), norm="l2").astype(np.float32)
            semantic_raw = (self.dense_matrix @ q_dense.T).ravel().astype(np.float32)
        else:
            semantic_raw = lexical_raw.copy()

        semantic_clipped = np.clip(semantic_raw, 0.0, None)
        lex_norm = min_max_normalize(lexical_raw)
        sem_norm = min_max_normalize(semantic_clipped)

        if mode == "lexical":
            combined = lexical_raw
        elif mode == "semantic":
            combined = semantic_clipped
        else:
            combined = alpha * sem_norm + (1.0 - alpha) * lex_norm

        top_indices = np.argsort(combined)[::-1][:top_k]
        hits: list[RetrievalHit] = []
        for rank, idx in enumerate(top_indices, start=1):
            hits.append(
                RetrievalHit(
                    chunk=self.chunks[int(idx)],
                    lexical_score=round(float(lexical_raw[idx]), 4),
                    semantic_score=round(float(semantic_clipped[idx]), 4),
                    fused_score=round(float(combined[idx]), 4),
                    rank=rank,
                )
            )
        return hits
