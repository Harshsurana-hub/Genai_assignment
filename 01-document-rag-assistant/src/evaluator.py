"""Information retrieval evaluation metrics: Precision@K, Recall@K, MRR, and NDCG@K."""

from dataclasses import dataclass
import math

from .retrieval import HybridRetriever


@dataclass
class EvalCase:
    """A benchmark query with expected keywords/phrases in relevant chunks."""

    query: str
    expected_terms: list[str]


DEFAULT_EVAL_CASES = [
    EvalCase(
        query="high fever sudden body aches chills dry cough",
        expected_terms=["influenza", "fever", "cough"],
    ),
    EvalCase(
        query="shortness of breath dyspnea asthma panic attack",
        expected_terms=["shortness of breath", "dyspnea", "asthma"],
    ),
    EvalCase(
        query="swelling of lips tongue emergency red flag warning signs",
        expected_terms=["swelling", "emergency", "anaphylaxis"],
    ),
    EvalCase(
        query="acute sinusitis rhinosinusitis paranasal sinus",
        expected_terms=["sinusitis", "sinus"],
    ),
    EvalCase(
        query="persistent fatigue weakness possible conditions",
        expected_terms=["fatigue", "weakness"],
    ),
]


def _is_relevant(text: str, expected_terms: list[str]) -> bool:
    lower = text.lower()
    matches = sum(1 for term in expected_terms if term.lower() in lower)
    return matches >= max(1, len(expected_terms) // 2)


def compute_metrics(
    retriever: HybridRetriever,
    cases: list[EvalCase] | None = None,
    k: int = 5,
    mode: str = "hybrid",
) -> dict:
    """Evaluate retrieval quality across benchmark cases."""
    eval_cases = cases or DEFAULT_EVAL_CASES
    if not retriever.chunks:
        return {"k": k, "mode": mode, "num_queries": 0, "precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    precisions, recalls, rrs, ndcgs = [], [], [], []
    for case in eval_cases:
        total_relevant = sum(1 for c in retriever.chunks if _is_relevant(c.text, case.expected_terms))
        hits = retriever.search(case.query, top_k=k, mode=mode)
        rel_flags = [1 if _is_relevant(h.chunk.text, case.expected_terms) else 0 for h in hits]

        precisions.append(sum(rel_flags) / k if k else 0.0)
        recalls.append(sum(rel_flags) / total_relevant if total_relevant > 0 else 0.0)

        rr = 0.0
        for idx, flag in enumerate(rel_flags, start=1):
            if flag:
                rr = 1.0 / idx
                break
        rrs.append(rr)

        dcg = sum(flag / math.log2(idx + 1) for idx, flag in enumerate(rel_flags, start=1))
        ideal_count = min(k, total_relevant)
        idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_count + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    n = len(eval_cases)
    return {
        "k": k,
        "mode": mode,
        "num_queries": n,
        "precision_at_k": round(sum(precisions) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "ndcg_at_k": round(sum(ndcgs) / n, 4),
    }
