"""
Upload routes.

Handles the full ingestion pipeline for one or more PDF uploads:
save to disk -> extract text (column-aware) -> detect sections ->
chunk into token-bounded pieces -> embed and store in the vector database.

Also exposes list and delete endpoints for managing uploaded papers.
"""

import re
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile

from core.config import settings
from core.pdf_loader import PDFLoadError, load_pdf
from core.section_detector import build_page_boundaries, detect_sections
from core.chunking import chunk_sections
from core.vectorstore import add_chunks, delete_paper, list_papers
from models.schemas import (
    DeletePaperResponse,
    PaperListResponse,
    PaperSummary,
    UploadedPaperInfo,
    UploadResponse,
)

router = APIRouter()

UPLOAD_DIR = Path(getattr(settings, "UPLOAD_DIR", "data/uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _slugify(stem: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    return slug or "paper"


def _generate_paper_id(filename: str) -> str:
    """
    Builds a readable, unique paper_id from the original filename,
    e.g. "RUDaSA Paper.pdf" -> "rudasa_paper_a1b2c3". The random suffix
    avoids collisions if two papers share a similar name.
    """
    stem = Path(filename).stem
    slug = _slugify(stem)
    suffix = uuid.uuid4().hex[:6]
    return f"{slug}_{suffix}"


@router.post("/upload", response_model=UploadResponse)
async def upload_papers(files: List[UploadFile] = File(...)):
    """
    Accepts one or more PDF files and processes each independently.
    If one file fails (corrupt PDF, scanned image with no extractable
    text, wrong file type, etc.), it is skipped and reported in
    `errors` while the rest continue processing.
    """
    results: List[UploadedPaperInfo] = []
    errors: List[str] = []

    for upload_file in files:
        if not upload_file.filename.lower().endswith(".pdf"):
            errors.append(f"{upload_file.filename}: not a PDF file, skipped")
            continue

        paper_id = _generate_paper_id(upload_file.filename)
        saved_path = UPLOAD_DIR / f"{paper_id}.pdf"

        try:
            contents = await upload_file.read()
            saved_path.write_bytes(contents)

            document = load_pdf(saved_path)
            page_boundaries = build_page_boundaries(document.pages)
            sections = detect_sections(document.full_text, page_boundaries)
            chunks = chunk_sections(
                sections=sections,
                paper_id=paper_id,
                filename=upload_file.filename,
            )

            if not chunks:
                errors.append(f"{upload_file.filename}: no chunks produced, skipped")
                saved_path.unlink(missing_ok=True)
                continue

            add_chunks(chunks)

            results.append(
                UploadedPaperInfo(
                    paper_id=paper_id,
                    filename=upload_file.filename,
                    total_pages=document.total_pages,
                    sections_detected=sections.names(),
                    chunks_created=len(chunks),
                )
            )

        except PDFLoadError as e:
            errors.append(f"{upload_file.filename}: {e}")
            saved_path.unlink(missing_ok=True)
        except Exception as e:
            errors.append(f"{upload_file.filename}: unexpected error - {e}")
            saved_path.unlink(missing_ok=True)

    if not results and errors:
        raise HTTPException(status_code=400, detail="; ".join(errors))

    return UploadResponse(papers=results, errors=errors)


@router.get("/papers", response_model=PaperListResponse)
async def get_papers():
    """Lists all papers currently stored in the vector database."""
    papers = list_papers()
    return PaperListResponse(
        papers=[PaperSummary(paper_id=p["paper_id"], filename=p["filename"]) for p in papers]
    )


@router.delete("/papers/{paper_id}", response_model=DeletePaperResponse)
async def remove_paper(paper_id: str):
    """Deletes a paper and all its chunks from the vector database."""
    deleted = delete_paper(paper_id)

    file_path = UPLOAD_DIR / f"{paper_id}.pdf"
    if file_path.exists():
        file_path.unlink()

    return DeletePaperResponse(paper_id=paper_id, deleted=bool(deleted))