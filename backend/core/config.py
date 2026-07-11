"""
Central configuration module.
Every other module reads settings from here instead of calling os.getenv directly.
This keeps all environment/config logic in one place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from the backend root directory
BACKEND_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_ROOT / ".env")


class Settings:
    """
    Holds all configuration values used across the project.
    Values are read once at import time.
    """

    # --- Groq LLM settings ---
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # --- Embedding model settings ---
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # --- Chunking settings ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 75))

    # --- Retrieval settings ---
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", 10))

    # --- Storage paths (resolved to absolute paths based on backend root) ---
    UPLOAD_DIR: Path = BACKEND_ROOT / os.getenv("UPLOAD_DIR", "data/uploads")
    CHROMA_DIR: Path = BACKEND_ROOT / os.getenv("CHROMA_DIR", "data/chroma_db")

    # --- Known research paper sections (used by section detector) ---
    KNOWN_SECTIONS = [
        "abstract",
        "introduction",
        "related work",
        "literature review",
        "background",
        "prior work",
        "methodology",
        "method",
        "methods",
        "materials and methods",
        "materials & methods",
        "experiments",
        "experimental setup",
        "experimental design",
        "approach",
        "proposed method",
        "proposed methodology",
        "proposed approach",
        "system design",
        "study design",
        "data collection",
        "dataset construction",
        "procedure",
        "results",
        "results and discussion",
        "discussion",
        "findings",
        "evaluation",
        "limitations",
        "conclusion",
        "future work",
        "future directions",
        "recommendations for future work",
        "research agenda",
        "directions for future research",
        "references",
        "acknowledgments",
    ]

    @classmethod
    def validate(cls) -> list[str]:
        """
        Checks that required settings are present.
        Returns a list of error messages (empty list means all good).
        """
        errors = []

        if not cls.GROQ_API_KEY:
            errors.append("GROQ_API_KEY is missing. Set it in your .env file.")

        if cls.CHUNK_OVERLAP >= cls.CHUNK_SIZE:
            errors.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

        return errors

    @classmethod
    def ensure_directories(cls) -> None:
        """Creates upload and chroma storage directories if they don't exist."""
        cls.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        cls.CHROMA_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()