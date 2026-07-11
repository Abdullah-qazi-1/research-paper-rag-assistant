"""
Chunking Engine module.

Splits each detected section's text into smaller, overlapping chunks that
are sized in TOKENS (not characters), which is what actually matters for
LLM context windows and embedding models.

Key design decisions (industry-standard practices for RAG on research
papers):
  1. Chunking is section-aware: a chunk never spans across two different
     sections (e.g. Methodology text never gets merged with Results text).
  2. Splitting is recursive: we try to break on paragraph boundaries first,
     then sentence boundaries, then word boundaries - never mid-word.
  3. Overlap (~15%) is kept between consecutive chunks so a sentence that
     falls near a chunk boundary isn't cut off without context.
  4. Every chunk carries rich metadata (paper, section, page, chunk index)
     so retrieval can filter and cite sources accurately.
"""

import tiktoken
from dataclasses import dataclass, field
from core.config import settings
from core.section_detector import DetectedSections, Section

# Tokenizer used purely for measuring chunk size consistently. cl100k_base
# is a good general-purpose tokenizer and doesn't require an API call.
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    """A single chunk of text ready to be embedded and stored."""
    chunk_id: str
    paper_id: str
    filename: str
    section: str
    page_number: int
    chunk_index: int  # position of this chunk within its section
    text: str
    token_count: int


def count_tokens(text: str) -> int:
    """Returns the number of tokens in a string using the project's tokenizer."""
    return len(_TOKENIZER.encode(text))


def chunk_sections(
    sections: DetectedSections,
    paper_id: str,
    filename: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """
    Converts all detected sections of a paper into a flat list of Chunks.

    Args:
        sections: Output of section_detector.detect_sections().
        paper_id: Unique ID for this paper (used in chunk metadata).
        filename: Original PDF filename (used in chunk metadata).
        chunk_size: Max tokens per chunk. Defaults to settings.CHUNK_SIZE.
        chunk_overlap: Token overlap between consecutive chunks. Defaults
            to settings.CHUNK_OVERLAP.

    Returns:
        List of Chunk objects, in section order.
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    all_chunks: list[Chunk] = []
    # Tracks how many chunks have already been assigned to each normalized
    # section name so far. Needed because two different headings can
    # normalize to the same section name (e.g. "Results" and "Discussion"
    # both become "results"), which would otherwise cause both to restart
    # numbering at 0 and produce duplicate, colliding chunk_ids.
    section_name_counters: dict[str, int] = {}

    for section in sections.sections:
        start_index = section_name_counters.get(section.name, 0)
        section_chunks = _chunk_single_section(
            section=section,
            paper_id=paper_id,
            filename=filename,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_index=start_index,
        )
        section_name_counters[section.name] = start_index + len(section_chunks)
        all_chunks.extend(section_chunks)

    return all_chunks


def _chunk_single_section(
    section: Section,
    paper_id: str,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
    start_index: int = 0,
) -> list[Chunk]:
    """Splits one section's text into token-bounded chunks with overlap."""
    # Reserve room for the overlap that will be prepended to each chunk
    # (except the first), so the final chunk size - after overlap is
    # added - still stays within chunk_size.
    split_budget = max(chunk_size - chunk_overlap, 1)

    pieces = _recursive_split(section.text, split_budget)
    pieces = _apply_overlap(pieces, chunk_overlap)

    chunks = []
    for offset, piece in enumerate(pieces):
        piece = piece.strip()
        if not piece:
            continue
        i = start_index + offset
        chunks.append(
            Chunk(
                chunk_id=f"{paper_id}_{section.name}_{i}",
                paper_id=paper_id,
                filename=filename,
                section=section.name,
                page_number=section.start_page,
                chunk_index=i,
                text=piece,
                token_count=count_tokens(piece),
            )
        )
    return chunks


def _recursive_split(text: str, chunk_size: int) -> list[str]:
    """
    Recursively splits text on the largest available boundary that keeps
    each piece under chunk_size tokens. Tries, in order:
        1. Paragraph breaks ("\\n\\n")
        2. Line breaks ("\\n")
        3. Sentence boundaries (". ")
        4. Word boundaries (" ")
    This mirrors LangChain's RecursiveCharacterTextSplitter strategy but
    measures size in tokens rather than characters, since token count is
    what actually determines whether a chunk fits an LLM context window.
    """
    if count_tokens(text) <= chunk_size:
        return [text] if text.strip() else []

    separators = ["\n\n", "\n", ". ", " "]
    return _split_with_separators(text, chunk_size, separators)


def _split_with_separators(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if not separators:
        # Last resort: hard cut by token count to guarantee we never exceed
        # chunk_size, even for a single unbroken long word/URL/table row.
        return _hard_split_by_tokens(text, chunk_size)

    separator = separators[0]
    remaining_separators = separators[1:]

    parts = text.split(separator)
    # Re-attach the separator so meaning/punctuation isn't lost, except
    # for the last part.
    parts = [p + separator for p in parts[:-1]] + [parts[-1]]

    chunks: list[str] = []
    current = ""

    for part in parts:
        candidate = current + part
        if count_tokens(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current)
            if count_tokens(part) > chunk_size:
                # This single part is still too big - recurse with a finer separator.
                chunks.extend(_split_with_separators(part, chunk_size, remaining_separators))
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current)

    return chunks


def _hard_split_by_tokens(text: str, chunk_size: int) -> list[str]:
    """Fallback: cuts raw token stream into fixed-size pieces, no separator available."""
    tokens = _TOKENIZER.encode(text)
    pieces = []
    for i in range(0, len(tokens), chunk_size):
        piece_tokens = tokens[i: i + chunk_size]
        pieces.append(_TOKENIZER.decode(piece_tokens))
    return pieces


def _apply_overlap(pieces: list[str], overlap_tokens: int) -> list[str]:
    """
    Prepends the tail of each chunk (in tokens) to the start of the next
    chunk, so a sentence or idea that falls right at a chunk boundary
    still has surrounding context in at least one chunk.
    """
    if overlap_tokens <= 0 or len(pieces) <= 1:
        return pieces

    overlapped = [pieces[0]]

    for i in range(1, len(pieces)):
        prev_tokens = _TOKENIZER.encode(pieces[i - 1])
        tail_tokens = prev_tokens[-overlap_tokens:] if len(prev_tokens) > overlap_tokens else prev_tokens
        tail_text = _TOKENIZER.decode(tail_tokens)
        overlapped.append(tail_text + pieces[i])

    return overlapped