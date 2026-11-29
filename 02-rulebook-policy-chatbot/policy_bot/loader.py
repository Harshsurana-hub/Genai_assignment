"""PDF extraction, artifact cleaning, and section-heading detection."""

from dataclasses import dataclass
from pathlib import Path
import re

from pypdf import PdfReader


@dataclass
class HandbookPage:
    page_number: int
    raw_text: str
    cleaned_text: str


HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,70}|[A-Z][A-Z\s&/-]{4,60})$")


def clean_page_text(text: str) -> str:
    """Fix hyphenated line wraps, strip page footers, and normalize spacing."""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n([a-z])", r"\1", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"(?:Page\s*)?\d+(?:\s*of\s*\d+)?", stripped, flags=re.IGNORECASE):
            continue
        lines.append(stripped)
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def load_handbook(pdf_path: Path) -> list[HandbookPage]:
    """Load and clean all pages from the Employee Handbook PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Handbook PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[HandbookPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = clean_page_text(raw)
        if cleaned:
            pages.append(HandbookPage(page_number=idx, raw_text=raw, cleaned_text=cleaned))
    return pages
