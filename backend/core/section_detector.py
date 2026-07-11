"""
Section Detector module.

Takes the raw extracted text of a paper (from pdf_loader.py) and splits it
into labeled sections: abstract, introduction, methodology, results,
limitations, conclusion, future work, references, etc.

This is what makes queries like "give me the abstract" reliable - instead
of relying purely on semantic similarity search (which can retrieve the
wrong chunk for short, generic queries), we tag each piece of text with
its section up front. The retrieval layer can then filter by section
metadata directly.
"""

import re
from dataclasses import dataclass, field
from core.config import settings


@dataclass
class Section:
    """A single detected section of a paper."""
    name: str          # normalized section name, e.g. "abstract"
    raw_heading: str   # the exact heading text as it appeared in the PDF
    text: str          # the section's body text
    start_page: int    # page number where this section begins


@dataclass
class DetectedSections:
    """All sections detected in a paper, plus any leftover unclassified text."""
    sections: list[Section] = field(default_factory=list)

    def get(self, section_name: str) -> str | None:
        """Returns the combined text of all sections matching a given name."""
        matches = [s.text for s in self.sections if s.name == section_name]
        return "\n\n".join(matches) if matches else None

    def names(self) -> list[str]:
        """Returns the list of distinct section names detected, in order."""
        seen = []
        for s in self.sections:
            if s.name not in seen:
                seen.append(s.name)
        return seen


# Matches a heading line like "1. Introduction", "II. METHODOLOGY", "Abstract",
# "3.2 Results and Discussion", "9. Discussion, Limitations and Future Work".
# Headings are short standalone lines, so beyond the known section name we
# allow up to ~50 extra characters of trailing words (e.g. "and Future Work"),
# but reject lines that look like normal sentences (end with a period, or are
# clearly too long to be a heading).
_HEADING_NUMBER_PREFIX = r"^(?:(?:[0-9]+\.?[0-9]*\.?|I{1,3}V?\.?|IV\.?|V\.?)\s+)?"
_MAX_TRAILING_HEADING_CHARS = 50


def _build_section_pattern() -> re.Pattern:
    """
    Builds a single regex that matches a line if it (optionally after a
    heading number) STARTS WITH one of the known section names. A short
    amount of trailing text is allowed after the name (e.g. "Methodology
    and System Design"), but the line must not end in a period and must
    stay under a max length, which keeps normal body-text sentences that
    happen to start with a matching word from being misdetected as headings.
    """
    names_pattern = "|".join(re.escape(name) for name in settings.KNOWN_SECTIONS)
    pattern = (
        rf"{_HEADING_NUMBER_PREFIX}({names_pattern})"
        rf"(?P<trailing>[^.\n]{{0,{_MAX_TRAILING_HEADING_CHARS}}})?"
        rf"\s*$"
    )
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


_SECTION_PATTERN = _build_section_pattern()


def _normalize_section_name(raw_name: str) -> str:
    """
    Maps near-duplicate section headings to one canonical name.
    E.g. 'method' and 'materials and methods' both become 'methodology'.
    """
    raw = raw_name.strip().lower()

    aliases = {
        # methodology variants
        "method": "methodology",
        "methods": "methodology",
        "materials and methods": "methodology",
        "materials & methods": "methodology",
        "experiments": "methodology",
        "experimental setup": "methodology",
        "experimental design": "methodology",
        "approach": "methodology",
        "proposed method": "methodology",
        "proposed methodology": "methodology",
        "proposed approach": "methodology",
        "system design": "methodology",
        "study design": "methodology",
        "data collection": "methodology",
        "dataset construction": "methodology",
        "procedure": "methodology",
        # related work variants
        "literature review": "related work",
        "background": "related work",
        "prior work": "related work",
        # results variants
        "discussion": "results",
        "results and discussion": "results",
        "findings": "results",
        "evaluation": "results",
        # future work variants
        "future directions": "future work",
        "recommendations for future work": "future work",
        "research agenda": "future work",
        "directions for future research": "future work",
    }

    return aliases.get(raw, raw)


def detect_sections(full_text: str, page_boundaries: list[tuple[int, int]] | None = None) -> DetectedSections:
    """
    Splits full paper text into labeled sections based on heading detection.

    Args:
        full_text: The complete extracted text of the paper (all pages joined).
        page_boundaries: Optional list of (char_start_index, page_number) pairs
            used to figure out which page a given section starts on. If not
            provided, start_page defaults to 1 for all sections.

    Returns:
        DetectedSections containing an ordered list of Section objects.
        Any text before the first detected heading (title, authors, abstract
        if it appears without an explicit "Abstract" heading) is captured
        as a section named "front_matter".
    """
    matches = list(_SECTION_PATTERN.finditer(full_text))

    result = DetectedSections()

    if not matches:
        # No headings detected at all - return everything as one block.
        result.sections.append(
            Section(
                name="full_text",
                raw_heading="",
                text=full_text.strip(),
                start_page=1,
            )
        )
        return result

    # Text before the very first heading (title, authors, and often the
    # abstract itself if it has no literal "Abstract" label above it).
    front_matter = full_text[: matches[0].start()].strip()
    if front_matter:
        result.sections.append(
            Section(
                name="front_matter",
                raw_heading="",
                text=front_matter,
                start_page=_find_page_for_offset(0, page_boundaries),
            )
        )

    for i, match in enumerate(matches):
        raw_heading = match.group(1).strip()
        section_name = _normalize_section_name(raw_heading)

        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        body_text = full_text[body_start:body_end].strip()

        if not body_text:
            continue

        if section_name == "abstract":
            body_text = _strip_repeated_header_boilerplate(body_text)

        result.sections.append(
            Section(
                name=section_name,
                raw_heading=raw_heading,
                text=body_text,
                start_page=_find_page_for_offset(match.start(), page_boundaries),
            )
        )

    return result


# Matches an email address, used to detect the end of a repeated
# title/author/affiliation block that some paper templates print again
# right after the "Abstract" heading, before the actual abstract text.
_EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _strip_repeated_header_boilerplate(text: str, search_window: int = 400) -> str:
    """
    Some paper templates repeat the title, author names, and affiliation
    right after the "Abstract" heading before the real abstract paragraph
    begins (a page-header layout artifact). When an email address appears
    within the first `search_window` characters, everything up to and
    including that email is almost certainly this repeated boilerplate
    rather than the abstract itself, so it is removed.
    """
    window = text[:search_window]
    match = _EMAIL_PATTERN.search(window)
    if match:
        return text[match.end():].strip()
    return text


def _find_page_for_offset(char_offset: int, page_boundaries: list[tuple[int, int]] | None) -> int:
    """Finds which page a character offset falls on, given page boundaries."""
    if not page_boundaries:
        return 1

    page_number = 1
    for start_offset, page_num in page_boundaries:
        if char_offset >= start_offset:
            page_number = page_num
        else:
            break
    return page_number


def build_page_boundaries(pages: list) -> list[tuple[int, int]]:
    """
    Given a list of PageContent objects (from pdf_loader.py), returns a list
    of (char_start_offset, page_number) pairs describing where each page's
    text begins in the joined full_text string. Assumes pages were joined
    with "\\n\\n" between them, matching pdf_loader.load_pdf's behavior.
    """
    boundaries = []
    offset = 0
    for page in pages:
        boundaries.append((offset, page.page_number))
        offset += len(page.text) + 2  # +2 accounts for the "\n\n" separator
    return boundaries