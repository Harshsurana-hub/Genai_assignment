"""Strict handbook-grounded policy responder."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv

from .indexer import ClauseMatch

load_dotenv()


@dataclass
class PolicyReply:
    answer: str
    matches: list[ClauseMatch]
    found_in_handbook: bool


def _format_extractive_reply(matches: list[ClauseMatch]) -> str:
    lines = ["According to the Employee Handbook:"]
    for m in matches:
        lines.append(
            f"- [{m.clause.section_title} | Page {m.clause.page_number}]: {m.clause.text}"
        )
    return "\n".join(lines)


def answer_policy_question(question: str, matches: list[ClauseMatch]) -> PolicyReply:
    """Answer strictly from retrieved handbook clauses without inventing rules."""
    if not matches:
        return PolicyReply(
            answer="This information is not covered in the provided Employee Handbook.",
            matches=[],
            found_in_handbook=False,
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_id = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    if not api_key:
        return PolicyReply(
            answer=_format_extractive_reply(matches),
            matches=matches,
            found_in_handbook=True,
        )

    context = "\n\n".join(
        f"[Section: {m.clause.section_title}, Page {m.clause.page_number}]\n{m.clause.text}"
        for m in matches
    )
    prompt = (
        "You are an Employee Handbook compliance assistant.\n"
        "Answer the employee's question using ONLY the provided handbook excerpts.\n"
        "Rules:\n"
        "1. Do not invent or extrapolate policies.\n"
        "2. If the answer is missing from the excerpts, explicitly say it is not in the handbook.\n"
        "3. Cite the section and page number in your answer.\n"
        "4. Do not assume values for placeholders.\n\n"
        f"Handbook Excerpts:\n{context}\n\n"
        f"Question: {question}\n\nAnswer:"
    )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        res = client.models.generate_content(model=model_id, contents=prompt)
        text = (res.text or "").strip() or _format_extractive_reply(matches)
        return PolicyReply(answer=text, matches=matches, found_in_handbook=True)
    except Exception:
        return PolicyReply(
            answer=_format_extractive_reply(matches),
            matches=matches,
            found_in_handbook=True,
        )
