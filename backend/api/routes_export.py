"""
Export route.

ASSUMPTION TO VERIFY: this assumes core/pdf_export.py exposes a function
    export_text_to_pdf(text: str, title: str) -> str
that writes a PDF to disk and returns its file path. I have not seen your
actual pdf_export.py yet, so if the function name or signature differs,
share that file and I will correct the import and call below.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from core.pdf_export import export_text_to_pdf
from models.schemas import ExportRequest

router = APIRouter()


@router.post("/export")
async def export_to_pdf(request: ExportRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Nothing to export: text is empty")

    try:
        file_path = export_text_to_pdf(request.text, request.title)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {e}")

    path = Path(file_path)
    if not path.exists():
        raise HTTPException(status_code=500, detail="Export did not produce a file")

    return FileResponse(
        path=path,
        media_type="application/pdf",
        filename=path.name,
    )