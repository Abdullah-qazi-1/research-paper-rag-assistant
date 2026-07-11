"""
Vector Store module.

Wraps ChromaDB to provide two complementary retrieval paths:

  1. Metadata-filtered lookup - used when we already know exactly what
     we want (e.g. "give me the abstract of paper X"). This bypasses
     semantic search entirely and is 100% deterministic, which is what
     solves the "short generic query returns wrong chunk" problem.

  2. Semantic similarity search - used for free-form questions where we
     don't know in advance which section(s) hold the answer. Can
     optionally be combined with metadata filters (e.g. "search only
     within these paper_ids").

ChromaDB is used in local persistent mode - no server, no external
service, everything lives on disk under settings.CHROMA_DIR.
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from core.config import settings
from core.chunking import Chunk
from core.embeddings import embed_texts, embed_query

_COLLECTION_NAME = "research_papers"

_client: "chromadb.ClientAPI | None" = None
_collection = None


def get_client():
    """Returns a cached persistent ChromaDB client."""
    global _client
    if _client is None:
        settings.ensure_directories()
        _client = chromadb.PersistentClient(
            path=str(settings.CHROMA_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_collection():
    """Returns a cached handle to the single collection used by this app."""
    global _collection
    if _collection is None:
        client = get_client()
        _collection = client.get_or_create_collection(name=_COLLECTION_NAME)
    return _collection


def add_chunks(chunks: list[Chunk]) -> int:
    """
    Embeds and stores a list of chunks in ChromaDB.

    Returns:
        Number of chunks successfully added.
    """
    if not chunks:
        return 0

    collection = get_collection()

    texts = [c.text for c in chunks]
    vectors = embed_texts(texts)

    ids = [c.chunk_id for c in chunks]
    metadatas = [
        {
            "paper_id": c.paper_id,
            "filename": c.filename,
            "section": c.section,
            "page_number": c.page_number,
            "chunk_index": c.chunk_index,
            "token_count": c.token_count,
        }
        for c in chunks
    ]

    collection.add(
        ids=ids,
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas,
    )

    return len(chunks)


def get_section_text(
    paper_id: str,
    section: str,
) -> list[dict]:
    """
    Deterministic lookup: returns all chunks for a specific section of a
    specific paper, ordered by chunk_index. Use this for direct requests
    like "give me the abstract" instead of semantic search, since it is
    guaranteed accurate rather than similarity-dependent.

    Returns:
        List of dicts with keys: text, page_number, chunk_index.
        Empty list if no matching chunks exist.
    """
    collection = get_collection()

    results = collection.get(
        where={
            "$and": [
                {"paper_id": {"$eq": paper_id}},
                {"section": {"$eq": section}},
            ]
        }
    )

    combined = [
        {
            "text": doc,
            "page_number": meta["page_number"],
            "chunk_index": meta["chunk_index"],
        }
        for doc, meta in zip(results["documents"], results["metadatas"])
    ]

    combined.sort(key=lambda x: x["chunk_index"])
    return combined


def semantic_search(
    query: str,
    top_k: int | None = None,
    paper_ids: list[str] | None = None,
    section: str | None = None,
) -> list[dict]:
    """
    Runs semantic similarity search against the vector store.

    Args:
        query: The user's natural-language question.
        top_k: Number of results to return. Defaults to settings.TOP_K_RESULTS.
        paper_ids: If provided, restricts search to only these papers.
        section: If provided, restricts search to only this section
            (e.g. only search within "methodology" chunks).

    Returns:
        List of dicts with keys: text, paper_id, filename, section,
        page_number, distance (lower = more similar).
    """
    top_k = top_k or settings.TOP_K_RESULTS
    collection = get_collection()

    query_vector = embed_query(query)

    where_filter = _build_where_filter(paper_ids, section)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=where_filter if where_filter else None,
    )

    output = []
    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    for doc, meta, dist in zip(documents, metadatas, distances):
        output.append(
            {
                "text": doc,
                "paper_id": meta["paper_id"],
                "filename": meta["filename"],
                "section": meta["section"],
                "page_number": meta["page_number"],
                "distance": dist,
            }
        )

    return output


def _build_where_filter(paper_ids: list[str] | None, section: str | None) -> dict | None:
    """Builds a ChromaDB 'where' filter from optional paper_id and section constraints."""
    conditions = []

    if paper_ids:
        if len(paper_ids) == 1:
            conditions.append({"paper_id": {"$eq": paper_ids[0]}})
        else:
            conditions.append({"paper_id": {"$in": paper_ids}})

    if section:
        conditions.append({"section": {"$eq": section}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def delete_paper(paper_id: str) -> None:
    """Removes all chunks belonging to a given paper from the vector store."""
    collection = get_collection()
    collection.delete(where={"paper_id": {"$eq": paper_id}})


def list_papers() -> list[dict]:
    """
    Returns a summary of distinct papers currently stored, derived from
    chunk metadata (paper_id + filename pairs).
    """
    collection = get_collection()
    results = collection.get()

    seen = {}
    for meta in results["metadatas"]:
        pid = meta["paper_id"]
        if pid not in seen:
            seen[pid] = meta["filename"]

    return [{"paper_id": pid, "filename": fname} for pid, fname in seen.items()]