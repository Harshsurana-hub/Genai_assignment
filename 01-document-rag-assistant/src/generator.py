"""Evidence-grounded answer synthesis with citation enforcement and hallucination control."""

from dataclasses import dataclass
import re

from .config import settings
from .retrieval import RetrievalHit


@dataclass
class GeneratedAnswer:
    """Structured RAG response with citations and grounding status."""

    answer: str
    citations: list[dict]
    grounded: bool
    mode_used: str


def _extractive_fallback(query: str, hits: list[RetrievalHit]) -> str:
    """Synthesize a concise, strictly grounded answer directly from top retrieved sentences."""
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored_sentences: list[tuple[int, int, str]] = []

    for idx, hit in enumerate(hits[:3], start=1):
        for sent in re.split(r"(?<=[.!?])\s+", hit.chunk.text):
            clean = sent.strip()
            if len(clean) < 20:
                continue
            overlap = len(query_terms & set(re.findall(r"[a-z0-9]+", clean.lower())))
            scored_sentences.append((overlap, idx, clean))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    selected = scored_sentences[:3]
    if not selected:
        return f"Based on the retrieved passages [Source 1]: {hits[0].chunk.text[:350]}..."

    bullets = [f"- {sent} [Source {src_idx}]" for _, src_idx, sent in selected]
    return "Key findings from the indexed documents:\n" + "\n".join(bullets)


def generate_answer(
    query: str,
    hits: list[RetrievalHit],
    min_relevance: float | None = None,
) -> GeneratedAnswer:
    """Generate a cited answer or return an insufficient-context guard response."""
    threshold = settings.min_relevance_score if min_relevance is None else min_relevance

    if not hits or (hits[0].lexical_score < 0.02 and hits[0].semantic_score < threshold):
        return GeneratedAnswer(
            answer=(
                "Insufficient relevant context was found in the indexed documents to answer this "
                "question reliably. Please upload a relevant document or rephrase your query."
            ),
            citations=[],
            grounded=False,
            mode_used="insufficient_context",
        )

    citations = [
        {
            "source_number": idx,
            "chunk_id": hit.chunk.chunk_id,
            "filename": hit.chunk.filename,
            "page_number": hit.chunk.page_number,
            "fused_score": hit.fused_score,
            "lexical_score": hit.lexical_score,
            "semantic_score": hit.semantic_score,
            "excerpt": hit.chunk.text[:240] + ("..." if len(hit.chunk.text) > 240 else ""),
        }
        for idx, hit in enumerate(hits, start=1)
    ]

    if not settings.gemini_api_key:
        return GeneratedAnswer(
            answer=_extractive_fallback(query, hits),
            citations=citations,
            grounded=True,
            mode_used="extractive_fallback",
        )

    context_blocks = "\n\n".join(
        f"[Source {idx}] ({hit.chunk.filename}, Page {hit.chunk.page_number}):\n{hit.chunk.text}"
        for idx, hit in enumerate(hits, start=1)
    )
    prompt = (
        "You are a strict research assistant. Answer the user's question using ONLY the "
        "provided sources. Cite every factual claim inline using [Source N]. If the sources "
        "do not contain enough information, state that clearly.\n\n"
        f"Sources:\n{context_blocks}\n\n"
        f"Question: {query}\n\nAnswer:"
    )

    try:
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
        )
        text = (response.text or "").strip()
        if not text:
            text = _extractive_fallback(query, hits)
        return GeneratedAnswer(
            answer=text,
            citations=citations,
            grounded=True,
            mode_used=f"gemini:{settings.gemini_model}",
        )
    except Exception:
        return GeneratedAnswer(
            answer=_extractive_fallback(query, hits),
            citations=citations,
            grounded=True,
            mode_used="extractive_fallback",
        )
