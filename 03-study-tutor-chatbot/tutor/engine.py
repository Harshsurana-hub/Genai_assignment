"""Quick Tutor response engine producing 1-line answers or structured JSON study cards."""

import json
import os
import re
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from .knowledge import StudyChunk, StudyKnowledgeBase
from .memory import SessionMemoryStore

load_dotenv()

CARD_TRIGGER_WORDS = ("compare", "difference", "vs", "steps", "how to", "fix", "debug", "list", "key points")


class StudyCard(BaseModel):
    card_type: Literal["comparison", "steps", "keypoints", "codefix"]
    title: str
    items: list[str]


class TutorReply(BaseModel):
    format: Literal["oneliner", "card"]
    answer: str
    card: StudyCard | None = None
    sources: list[str] = []


def _wants_card(question: str) -> bool:
    q = question.lower()
    return any(tok in q for tok in CARD_TRIGGER_WORDS)


def _offline_reply(question: str, chunks: list[StudyChunk]) -> TutorReply:
    sources = [f"{c.source} (p.{c.page})" for c in chunks]
    if chunks:
        first_sent = re.split(r"(?<=[.!?])\s+", chunks[0].text)[0].strip()
    else:
        first_sent = "No matching study notes found; provide GEMINI_API_KEY for general tutoring."

    if _wants_card(question):
        bullets = []
        for c in chunks[:3]:
            snippet = re.split(r"(?<=[.!?])\s+", c.text)[0].strip()
            bullets.append(snippet[:160])
        if not bullets:
            bullets = [first_sent]
        return TutorReply(
            format="card",
            answer=first_sent,
            card=StudyCard(
                card_type="keypoints",
                title=f"Study Card: {question[:60]}",
                items=bullets,
            ),
            sources=sources,
        )

    return TutorReply(format="oneliner", answer=first_sent, card=None, sources=sources)


class QuickTutorEngine:
    """Combines session memory, TF-IDF study notes, and Gemini structured output."""

    def __init__(self, kb: StudyKnowledgeBase, memory: SessionMemoryStore):
        self.kb = kb
        self.memory = memory

    def ask(self, question: str, session_id: str = "default") -> TutorReply:
        chunks = self.kb.search(question, top_k=3)
        history = self.memory.get_recent(session_id)
        sources = [f"{c.source} (p.{c.page})" for c in chunks]

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model_id = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

        if not api_key:
            reply = _offline_reply(question, chunks)
            self.memory.add_turn(session_id, question, reply.answer)
            return reply

        context_str = "\n".join(f"- ({c.source} p.{c.page}) {c.text}" for c in chunks) or "None"
        history_str = "\n".join(f"{m['role']}: {m['content']}" for m in history) or "None"

        system_prompt = (
            "You are StudySpark, an ultra-concise AI Quick Tutor.\n"
            "Return ONLY valid JSON matching this schema:\n"
            '{"format": "oneliner" | "card", "answer": "1-line direct answer", '
            '"card": null | {"card_type": "comparison"|"steps"|"keypoints"|"codefix", "title": "...", "items": ["..."]}}\n'
            "Use 'oneliner' for simple definitions/facts. Use 'card' for comparisons, multi-step processes, key points, or code fixes.\n\n"
            f"Study Notes Context:\n{context_str}\n\n"
            f"Recent Conversation:\n{history_str}\n\n"
            f"Student Question: {question}"
        )

        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            res = client.models.generate_content(model=model_id, contents=system_prompt)
            raw = (res.text or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
            parsed = json.loads(raw)
            reply = TutorReply(**parsed, sources=sources)
        except Exception:
            reply = _offline_reply(question, chunks)

        self.memory.add_turn(session_id, question, reply.answer)
        return reply
