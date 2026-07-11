"""
PDF Loader module.

Responsible for extracting text from research paper PDFs in a way that
respects reading order (important for multi-column academic papers) and
keeps track of which page each piece of text came from.

This module intentionally does NOT do section detection or chunking -
that happens in section_detector.py and chunking.py. This keeps each
module focused on a single responsibility.
"""

import fitz  # PyMuPDF
import re
from pathlib import Path
from dataclasses import dataclass


# Some journal PDF templates (notably Elsevier journals like "Data in
# Brief") render section headings such as ABSTRACT with visual letter
# spacing baked into the PDF itself. PyMuPDF then extracts this as
# literal spaced-out characters: "A B S T R A C T" instead of
# "ABSTRACT". Left as-is, this text never matches the section-heading
# regex in section_detector.py, so the abstract silently falls into
# "front_matter" instead of being tagged as its own section - which is
# why a deterministic abstract lookup can come back empty even though
# the abstract is clearly present in the PDF. This collapses runs of
# 3+ single uppercase letters separated by single spaces back into one
# word, e.g. "A B S T R A C T" -> "ABSTRACT".
_SPACED_CAPS_PATTERN = re.compile(r"\b(?:[A-Z]\s){2,}[A-Z]\b")


def _collapse_spaced_letters(text: str) -> str:
    return _SPACED_CAPS_PATTERN.sub(lambda m: m.group(0).replace(" ", ""), text)


@dataclass
class PageContent:
    """Holds extracted text for a single PDF page."""
    page_number: int  # 1-indexed, human-friendly
    text: str


@dataclass
class PaperDocument:
    """Holds the full extracted content of one PDF paper."""
    filename: str
    total_pages: int
    pages: list[PageContent]
    full_text: str  # all pages joined together, used for section detection


class PDFLoadError(Exception):
    """Raised when a PDF cannot be opened or read."""
    pass


def load_pdf(file_path: str | Path) -> PaperDocument:
    """
    Opens a PDF and extracts text page by page.

    Uses PyMuPDF's "blocks" extraction mode instead of plain get_text().
    Blocks mode returns text grouped by layout blocks (columns, paragraphs)
    sorted in natural reading order, which is critical for academic papers
    that use two-column layouts. Plain text extraction often scrambles
    column order and breaks phrases like the abstract in half.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        PaperDocument with page-wise and full text.

    Raises:
        PDFLoadError: if the file cannot be opened or contains no readable text.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise PDFLoadError(f"File not found: {file_path}")

    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise PDFLoadError(f"Could not open PDF '{file_path.name}': {e}")

    pages: list[PageContent] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_text = _extract_page_text_in_reading_order(page)
        page_text = _collapse_spaced_letters(page_text)
        pages.append(PageContent(page_number=page_index + 1, text=page_text))

    doc.close()

    full_text = "\n\n".join(p.text for p in pages)

    if not full_text.strip():
        raise PDFLoadError(
            f"No extractable text found in '{file_path.name}'. "
            f"It may be a scanned/image-only PDF that requires OCR."
        )

    return PaperDocument(
        filename=file_path.name,
        total_pages=len(pages),
        pages=pages,
        full_text=full_text,
    )


def _extract_page_text_in_reading_order(page: "fitz.Page") -> str:
    """
    Extracts text from a single page respecting column layout.

    PyMuPDF's "blocks" mode returns tuples of:
        (x0, y0, x1, y1, text, block_no, block_type)

    Research paper pages come in two common layouts:
      - Single column (most title pages, some journals): blocks span most
        of the page width. Here we just sort top to bottom.
      - Two column (most conference papers): blocks are narrow and sit
        clearly in either the left or right half of the page. Here a
        naive top-to-bottom sort interleaves the two columns and produces
        scrambled text - the root cause of things like a broken or
        incomplete abstract.

    We auto-detect which layout a page uses by checking how many blocks
    are "narrow" (less than 60% of page width). If most blocks are narrow,
    we treat it as two-column and read the left column fully before the
    right column. Otherwise we fall back to a simple top-to-bottom sort.
    """
    blocks = page.get_text("blocks")

    if not blocks:
        return ""

    page_width = page.rect.width
    midpoint_x = page_width / 2

    cleaned_blocks = []
    for block in blocks:
        x0, y0, x1, y1, text, *_ = block
        text = text.strip()
        if not text:
            continue
        cleaned_blocks.append((x0, y0, x1, y1, text))

    if not cleaned_blocks:
        return ""

    narrow_blocks = [b for b in cleaned_blocks if (b[2] - b[0]) < (page_width * 0.6)]
    is_two_column = len(narrow_blocks) >= len(cleaned_blocks) * 0.6

    if not is_two_column:
        # Single column: simple top-to-bottom, left-to-right for same row
        cleaned_blocks.sort(key=lambda b: (round(b[1]), b[0]))
        return "\n".join(b[4] for b in cleaned_blocks)

    left_column = []
    right_column = []

    for x0, y0, x1, y1, text in cleaned_blocks:
        block_center_x = (x0 + x1) / 2
        if block_center_x < midpoint_x:
            left_column.append((y0, text))
        else:
            right_column.append((y0, text))

    left_column.sort(key=lambda b: b[0])
    right_column.sort(key=lambda b: b[0])

    ordered_text = [text for _, text in left_column] + [text for _, text in right_column]

    return "\n".join(ordered_text)


def load_multiple_pdfs(file_paths: list[str | Path]) -> list[PaperDocument]:
    """
    Loads several PDFs at once. If one file fails, it is skipped and
    the rest continue processing rather than failing the whole batch.

    Returns:
        List of successfully loaded PaperDocument objects.
    """
    documents = []
    for path in file_paths:
        try:
            documents.append(load_pdf(path))
        except PDFLoadError as e:
            print(f"Skipping file due to error: {e}")
    return documents