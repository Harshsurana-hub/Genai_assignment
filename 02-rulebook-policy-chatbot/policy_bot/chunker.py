"""Section-aware paragraph chunker for workplace policy documents."""

from dataclasses import dataclass
import re

from .loader import HEADING_RE, HandbookPage


@dataclass
class PolicyClause:
    """A self-contained policy chunk with section and page metadata."""

    clause_id: str
    section_title: str
    page_number: int
    text: str


def split_into_clauses(
    pages: list[HandbookPage],
    target_words: int = 130,
    overlap_words: int = 25,
) -> list[PolicyClause]:
    """Chunk handbook pages while tracking active section headings."""
    clauses: list[PolicyClause] = []
    current_section = "General Policy"
    counter = 0

    for page in pages:
        raw_blocks = [p.strip() for p in re.split(r"\n{2,}", page.cleaned_text) if p.strip()]
        if len(raw_blocks) == 1:
            raw_blocks = [ln.strip() for ln in page.cleaned_text.splitlines() if ln.strip()]

        paragraphs: list[str] = []
        for blk in raw_blocks:
            if len(blk.split()) > target_words:
                paragraphs.extend(
                    s.strip() for s in re.split(r"(?<=[.!?])\s+", blk) if s.strip()
                )
            else:
                paragraphs.append(blk)

        buffer_words: list[str] = []

        for para in paragraphs:
            first_line = para.splitlines()[0].strip()
            if HEADING_RE.match(first_line) and len(first_line.split()) <= 10:
                if buffer_words:
                    counter += 1
                    clauses.append(
                        PolicyClause(
                            clause_id=f"clause_{counter:04d}",
                            section_title=current_section,
                            page_number=page.page_number,
                            text=" ".join(buffer_words),
                        )
                    )
                    buffer_words = []
                current_section = first_line

            words = para.split()
            if buffer_words and len(buffer_words) + len(words) > target_words:
                counter += 1
                clauses.append(
                    PolicyClause(
                        clause_id=f"clause_{counter:04d}",
                        section_title=current_section,
                        page_number=page.page_number,
                        text=" ".join(buffer_words),
                    )
                )
                buffer_words = buffer_words[-overlap_words:] if overlap_words > 0 else []

            buffer_words.extend(words)

        if buffer_words:
            counter += 1
            clauses.append(
                PolicyClause(
                    clause_id=f"clause_{counter:04d}",
                    section_title=current_section,
                    page_number=page.page_number,
                    text=" ".join(buffer_words),
                )
            )

    return clauses
