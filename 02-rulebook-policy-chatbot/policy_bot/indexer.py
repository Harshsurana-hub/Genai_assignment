"""BM25Okapi index with Maximal Marginal Relevance (MMR) diversity reranking."""

from dataclasses import dataclass
from pathlib import Path
import pickle
import re

import numpy as np
from rank_bm25 import BM25Plus

from .chunker import PolicyClause


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class ClauseMatch:
    clause: PolicyClause
    score: float


class HandbookIndex:
    """Persisted BM25Okapi index with MMR reranking."""

    def __init__(self, clauses: list[PolicyClause] | None = None):
        self.clauses: list[PolicyClause] = clauses or []
        self._tokenized: list[list[str]] = [tokenize(c.text) for c in self.clauses]
        self._bm25: BM25Plus | None = BM25Plus(self._tokenized) if self._tokenized else None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self.clauses, fh)

    @classmethod
    def load(cls, path: Path) -> "HandbookIndex":
        with path.open("rb") as fh:
            clauses = pickle.load(fh)
        return cls(clauses=clauses)

    def search(self, query: str, top_k: int = 3, mmr_lambda: float = 0.75) -> list[ClauseMatch]:
        """Retrieve top-k policy clauses balanced for relevance and diversity via MMR."""
        if not self._bm25 or not self.clauses:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        raw_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        if raw_scores.max() <= 0:
            return []

        q_set = set(q_tokens)
        has_overlap = any(bool(q_set & set(self._tokenized[i])) for i in range(len(self.clauses)))
        if not has_overlap:
            return []

        norm_scores = raw_scores / (raw_scores.max() + 1e-9)
        pool_size = min(len(self.clauses), max(top_k * 4, 12))
        candidate_ids = list(np.argsort(norm_scores)[::-1][:pool_size])

        selected: list[int] = []
        token_sets = {idx: set(self._tokenized[idx]) for idx in candidate_ids}

        while candidate_ids and len(selected) < top_k:
            best_idx = None
            best_mmr = -1e9
            for idx in candidate_ids:
                rel = float(norm_scores[idx])
                div = max((_jaccard(token_sets[idx], token_sets[s]) for s in selected), default=0.0)
                mmr_score = mmr_lambda * rel - (1.0 - mmr_lambda) * div
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            if best_idx is None:
                break
            selected.append(best_idx)
            candidate_ids.remove(best_idx)

        return [
            ClauseMatch(clause=self.clauses[idx], score=round(float(raw_scores[idx]), 4))
            for idx in selected
            if raw_scores[idx] > 0
        ]
