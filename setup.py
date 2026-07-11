"""
Run this once to generate the entire project folder structure.

Usage:
    python setup.py

Works on Windows, Mac, and Linux (pure Python, no bash needed).
"""

from pathlib import Path

ROOT = Path("ai-research-assistant")

# ---------- All folders to create ----------
FOLDERS = [
    ROOT / "backend" / "api",
    ROOT / "backend" / "core",
    ROOT / "backend" / "models",
    ROOT / "backend" / "data" / "uploads",
    ROOT / "backend" / "data" / "chroma_db",
    ROOT / "frontend",
]

# ---------- All empty files to create ----------
FILES = [
    # backend root files
    ROOT / "backend" / "main.py",
    ROOT / "backend" / "requirements.txt",
    ROOT / "backend" / ".env.example",

    # api module
    ROOT / "backend" / "api" / "__init__.py",
    ROOT / "backend" / "api" / "routes_upload.py",
    ROOT / "backend" / "api" / "routes_query.py",
    ROOT / "backend" / "api" / "routes_tasks.py",
    ROOT / "backend" / "api" / "routes_export.py",

    # core module
    ROOT / "backend" / "core" / "__init__.py",
    ROOT / "backend" / "core" / "config.py",
    ROOT / "backend" / "core" / "pdf_loader.py",
    ROOT / "backend" / "core" / "section_detector.py",
    ROOT / "backend" / "core" / "chunking.py",
    ROOT / "backend" / "core" / "embeddings.py",
    ROOT / "backend" / "core" / "vectorstore.py",
    ROOT / "backend" / "core" / "rag_chain.py",
    ROOT / "backend" / "core" / "prompts.py",
    ROOT / "backend" / "core" / "pdf_export.py",

    # models module
    ROOT / "backend" / "models" / "__init__.py",
    ROOT / "backend" / "models" / "schemas.py",

    # keep empty data folders alive in git
    ROOT / "backend" / "data" / "uploads" / ".gitkeep",
    ROOT / "backend" / "data" / "chroma_db" / ".gitkeep",

    # frontend files
    ROOT / "frontend" / "index.html",
    ROOT / "frontend" / "style.css",
    ROOT / "frontend" / "script.js",
]


def create_structure():
    for folder in FOLDERS:
        folder.mkdir(parents=True, exist_ok=True)

    for file in FILES:
        file.parent.mkdir(parents=True, exist_ok=True)
        if not file.exists():
            file.touch()

    print(f"Project structure created successfully under: {ROOT}/\n")
    print("Files created:")
    for file in sorted(FILES):
        print(f"  {file}")


if __name__ == "__main__":
    create_structure()