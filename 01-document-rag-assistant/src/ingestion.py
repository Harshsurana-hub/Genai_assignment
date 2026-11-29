"""Multi-format document ingestion (PDF, DOCX, TXT) with scanned-PDF detection."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from docx import Document as DocxDocument
from pypdf import PdfReader


class ScannedPDFError(ValueError):
    """Raised when a PDF contains no extractable text (image-only / scanned)."""


class UnsupportedFormatError(ValueError):
    """Raised when an uploaded file has an unsupported extension."""


@dataclass
class PageText:
    """Extracted text for a single page or logical section."""

    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    """Normalized document extraction result."""

    doc_id: str
    filename: str
    file_hash: str
    file_type: str
    pages: list[PageText]


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(file_path: Path) -> list[PageText]:
    reader = PdfReader(str(file_path))
    pages: list[PageText] = []
    total_chars = 0
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = normalize_whitespace(raw)
        total_chars += len(cleaned)
        if cleaned:
            pages.append(PageText(page_number=idx, text=cleaned))

    if len(reader.pages) > 0 and total_chars < 40:
        raise ScannedPDFError(
            f"'{file_path.name}' appears to be a scanned/image-only PDF. "
            "OCR preprocessing is required before indexing."
        )
    return pages


def extract_docx(file_path: Path) -> list[PageText]:
    doc = DocxDocument(str(file_path))
    blocks: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            blocks.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                blocks.append(row_text)
    combined = normalize_whitespace("\n\n".join(blocks))
    return [PageText(page_number=1, text=combined)] if combined else []


def extract_txt(file_path: Path) -> list[PageText]:
    raw = file_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")
    cleaned = normalize_whitespace(text)
    return [PageText(page_number=1, text=cleaned)] if cleaned else []


def ingest_file(file_path: Path) -> ExtractedDocument:
    """Extract text and metadata from PDF, DOCX, or TXT/MD files."""
    suffix = file_path.suffix.lower()
    raw_bytes = file_path.read_bytes()
    file_hash = compute_sha256(raw_bytes)
    doc_id = f"doc_{file_hash[:12]}"

    if suffix == ".pdf":
        pages = extract_pdf(file_path)
    elif suffix == ".docx":
        pages = extract_docx(file_path)
    elif suffix in {".txt", ".md"}:
        pages = extract_txt(file_path)
    else:
        raise UnsupportedFormatError(f"Unsupported file type: {suffix}")

    return ExtractedDocument(
        doc_id=doc_id,
        filename=file_path.name,
        file_hash=file_hash,
        file_type=suffix.lstrip("."),
        pages=pages,
    )
