"""Configuration settings for the Document RAG Assistant."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    chunk_max_words: int = int(os.getenv("CHUNK_MAX_WORDS", "220"))
    chunk_overlap_sentences: int = int(os.getenv("CHUNK_OVERLAP_SENTENCES", "2"))
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.55"))
    min_relevance_score: float = float(os.getenv("MIN_RELEVANCE_SCORE", "0.12"))
    storage_dir: Path = Path(os.getenv("STORAGE_DIR", "./storage"))

    def ensure_dirs(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "uploads").mkdir(parents=True, exist_ok=True)


settings = Settings()
