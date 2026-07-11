"""
RAG chain: connects vectorstore retrieval, task-specific prompts, and the
Groq LLM into a single callable interface used by the FastAPI routes.

Design notes:
- Retrieval always pulls top_k=10 chunks (industry-reasonable default for
  research paper QA) unless a deterministic section lookup applies.
- If the user question maps clearly to a known section (abstract,
  methodology, limitations, conclusion, etc.), a deterministic lookup is
  tried first. If nothing is found there, it falls back to semantic search.
- When MULTIPLE papers are selected, retrieval is done PER PAPER (either
  deterministic section lookup or a per-paper semantic search slice) so
  every selected paper is guaranteed to contribute context to the answer.
  Previously a single global top-K semantic search across all selected
  papers combined could let one paper's chunks crowd out the others.
- All LLM calls go through a single function so the model, temperature,
  and error handling stay in one place.
"""

from typing import List, Optional

from langchain_groq import ChatGroq

from core.config import settings
from core.vectorstore import get_section_text, semantic_search, list_papers
from core.prompts import TASK_PROMPTS

TOP_K = 10

KNOWN_SECTIONS = {
    "abstract",
    "introduction",
    "methodology",
    "results",
    "discussion",
    "limitations",
    "conclusion",
    "references",
}

_llm = None


def _get_llm():
    """
    Lazily creates the ChatGroq client on first real use, instead of at
    module import time. This means importing rag_chain.py (e.g. during
    tests, or when FastAPI loads routes) never fails just because the
    Groq/httpx environment isn't fully set up yet - it only matters once
    an actual LLM call is made.
    """
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            temperature=0.2,
        )
    return _llm


def call_llm(prompt: str) -> str:
    """Single entry point for all non-streaming LLM calls. Keeps model
    config centralized."""
    response = _get_llm().invoke(prompt)
    return response.content.strip()


def call_llm_stream(prompt: str):
    """
    Streaming counterpart to call_llm. Yields the answer piece by piece
    as the Groq model generates it, instead of waiting for the full
    response. Used by the /ask/stream route to power the typewriter
    effect on the frontend with real tokens (not a fake animation).
    """
    for chunk in _get_llm().stream(prompt):
        if chunk.content:
            yield chunk.content


def _format_chunks(chunks: List[dict]) -> str:
    """
    Turns retrieved chunks (each a dict with 'text', 'section', 'filename')
    into a single context block the LLM can read, tagging each chunk with
    its source so answers can reference where information came from.
    """
    formatted = []
    for chunk in chunks:
        section = chunk.get("section", "unknown")
        filename = chunk.get("filename", "unknown paper")
        text = chunk.get("text", "")
        formatted.append(f"[{filename} | {section}]\n{text}")
    return "\n\n".join(formatted)


def _format_section_results(paper_id: str, section: str, results: List[dict]) -> str:
    """
    Formats deterministic section-lookup results (from get_section_text,
    which returns dicts with only 'text', 'page_number', 'chunk_index' -
    no 'filename'/'section' keys) into the same bracketed-source format
    used by _format_chunks, so both retrieval paths feed the LLM
    consistently-labeled context.
    """
    combined_text = "\n".join(r["text"] for r in results)
    return f"[{paper_id} | {section}]\n{combined_text}"


def _resolve_paper_ids(paper_ids: Optional[List[str]]) -> List[str]:
    """
    Turns 'no selection' (None or an empty list, meaning 'search
    everything') into the explicit list of every paper_id currently in
    the library. Without this, 'search everything' fell back to one
    global top-K semantic search across all papers combined, letting
    one paper's chunks crowd out the rest - the same bug that used to
    affect explicit multi-select, just triggered by leaving the
    library checkboxes unselected instead.
    """
    if paper_ids:
        return paper_ids
    return [p["paper_id"] for p in list_papers()]


def _detect_section(question: str) -> Optional[str]:
    """Best-effort detection of whether a question is asking for a
    specific known section verbatim (e.g. 'give me the abstract')."""
    lowered = question.lower()
    for section in KNOWN_SECTIONS:
        if section in lowered:
            return section
    return None


def answer_question(question: str, paper_ids: Optional[List[str]] = None) -> str:
    """
    Handles free-form QA.

    - 0 or 1 paper selected: deterministic section lookup first (fast,
      exact), semantic search fallback - same behavior as before.
    - 2+ papers selected: retrieval is done PER PAPER (section lookup or
      a per-paper semantic search slice), so every selected paper is
      guaranteed to contribute context to the final answer instead of
      one paper's chunks dominating a single combined top-K search.
    """
    section = _detect_section(question)
    resolved_ids = _resolve_paper_ids(paper_ids)

    # --- Exactly one paper in play (explicitly selected, or the only
    # paper in the whole library) ---
    if len(resolved_ids) <= 1:
        single_id = resolved_ids[0] if resolved_ids else None

        if single_id and section:
            exact_text = get_section_text(single_id, section)
            if exact_text:
                context = _format_section_results(single_id, section, exact_text)
                prompt = TASK_PROMPTS["qa"](context, question)
                return call_llm(prompt)

        results = semantic_search(question, paper_ids=resolved_ids or None, top_k=TOP_K)
        context = _format_chunks(results)
        prompt = TASK_PROMPTS["qa"](context, question)
        return call_llm(prompt)

    # --- Multiple papers in play (explicitly selected, or 'search
    # everything' resolved to the whole library): retrieve per paper ---
    # Split the top_k budget across papers, but guarantee a minimum of 3
    # chunks per paper so a paper never gets fully squeezed out just
    # because another paper's chunks look more semantically similar.
    per_paper_k = max(TOP_K // len(resolved_ids), 3)
    context_parts = []

    for pid in resolved_ids:
        if section:
            exact_text = get_section_text(pid, section)
            if exact_text:
                context_parts.append(_format_section_results(pid, section, exact_text))
                continue  # exact section found, no need for semantic search here

        results = semantic_search(question, paper_ids=[pid], top_k=per_paper_k)
        context_parts.append(_format_chunks(results))

    context = "\n\n".join(context_parts)
    prompt = TASK_PROMPTS["qa"](context, question)
    return call_llm(prompt)


def summarize(paper_id: str) -> str:
    results = semantic_search(
        query="overview summary of the paper",
        paper_ids=[paper_id],
        top_k=TOP_K,
    )
    context = _format_chunks(results)
    prompt = TASK_PROMPTS["summarize"](context, paper_name=paper_id)
    return call_llm(prompt)


def compare(paper_a: str, paper_b: str) -> str:
    results_a = semantic_search(
        query="objective methodology results limitations",
        paper_ids=[paper_a],
        top_k=TOP_K,
    )
    results_b = semantic_search(
        query="objective methodology results limitations",
        paper_ids=[paper_b],
        top_k=TOP_K,
    )
    context_a = _format_chunks(results_a)
    context_b = _format_chunks(results_b)
    prompt = TASK_PROMPTS["compare"](context_a, context_b, paper_a, paper_b)
    return call_llm(prompt)


def _run_single_context_task(task: str, paper_ids: Optional[List[str]], query: str) -> str:
    """
    Shared helper for tasks that build ONE context block covering all
    selected papers (research gaps, methodology, limitations, future
    work, literature review). Like answer_question, this now retrieves
    per paper when multiple papers are selected, so the task doesn't
    silently end up describing only one paper's methodology/limitations/etc.
    """
    resolved_ids = _resolve_paper_ids(paper_ids)

    if len(resolved_ids) <= 1:
        results = semantic_search(query=query, paper_ids=resolved_ids or None, top_k=TOP_K)
        context = _format_chunks(results)
        prompt = TASK_PROMPTS[task](context)
        return call_llm(prompt)

    per_paper_k = max(TOP_K // len(resolved_ids), 3)
    context_parts = []
    for pid in resolved_ids:
        results = semantic_search(query=query, paper_ids=[pid], top_k=per_paper_k)
        context_parts.append(_format_chunks(results))

    context = "\n\n".join(context_parts)
    prompt = TASK_PROMPTS[task](context)
    return call_llm(prompt)


def research_gaps(paper_ids: Optional[List[str]] = None) -> str:
    return _run_single_context_task(
        "gaps", paper_ids, "limitations future work research gaps"
    )


def methodology(paper_ids: Optional[List[str]] = None) -> str:
    return _run_single_context_task(
        "methodology", paper_ids, "methodology data collection experimental setup"
    )


def limitations(paper_ids: Optional[List[str]] = None) -> str:
    return _run_single_context_task(
        "limitations", paper_ids, "limitations weaknesses constraints"
    )


def future_work(paper_ids: Optional[List[str]] = None) -> str:
    return _run_single_context_task(
        "future_work", paper_ids, "future work limitations conclusion"
    )


def literature_review(paper_ids: Optional[List[str]] = None) -> str:
    return _run_single_context_task(
        "literature_review", paper_ids, "related work background contributions"
    )