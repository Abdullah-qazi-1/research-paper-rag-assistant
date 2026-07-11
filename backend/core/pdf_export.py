"""
PDF Export module.

Converts a generated answer (summary, comparison, research gaps, etc.)
into a downloadable PDF file, so users can save results outside the app.

Uses fpdf2 - a lightweight, dependency-free PDF writer (no external
binaries needed, unlike wkhtmltopdf-style tools).
"""

import re
import uuid
from pathlib import Path

from fpdf import FPDF

from core.config import settings

EXPORT_DIR = Path(getattr(settings, "EXPORT_DIR", "data/exports"))
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


class PDFExportError(Exception):
    """Raised when a PDF cannot be generated."""
    pass


def _sanitize_for_pdf(text: str) -> str:
    """
    fpdf2's built-in fonts (Helvetica/Arial) only support the latin-1
    character set. Research paper text and LLM output can contain
    smart quotes, em dashes, or other unicode punctuation that would
    otherwise raise an encoding error. This normalizes common cases and
    drops anything else that still can't be encoded, rather than crashing
    the export.
    """
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u2026": "...",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    return text.encode("latin-1", errors="ignore").decode("latin-1")


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return slug or "export"


def export_text_to_pdf(text: str, title: str = "Research Assistant Export") -> str:
    """
    Writes the given text to a simple, readable PDF document with a
    title heading and body paragraphs.

    Args:
        text: The generated answer/summary/comparison text to export.
        title: A title shown at the top of the PDF and used to build
            the output filename.

    Returns:
        The absolute file path of the generated PDF.

    Raises:
        PDFExportError: if the PDF could not be created.
    """
    if not text or not text.strip():
        raise PDFExportError("Cannot export empty text to PDF")

    safe_title = _sanitize_for_pdf(title)
    safe_text = _sanitize_for_pdf(text)

    try:
        pdf = FPDF(format="A4")
        pdf.set_auto_page_break(auto=True, margin=20)
        pdf.add_page()

        pdf.set_font("Helvetica", style="B", size=16)
        pdf.multi_cell(0, 10, safe_title)
        pdf.ln(4)

        pdf.set_font("Helvetica", size=11)
        for paragraph in safe_text.split("\n\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            pdf.multi_cell(0, 7, paragraph)
            pdf.ln(3)

        filename = f"{_slugify(title)}_{uuid.uuid4().hex[:6]}.pdf"
        output_path = EXPORT_DIR / filename
        pdf.output(str(output_path))

        return str(output_path.resolve())

    except Exception as e:
        raise PDFExportError(f"Failed to generate PDF: {e}")