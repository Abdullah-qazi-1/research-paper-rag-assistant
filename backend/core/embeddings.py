"""
Embeddings module.

Converts chunk text into dense vector embeddings using a HuggingFace
sentence-transformers model, running fully locally (no API calls, no
cost). These vectors are what ChromaDB uses to perform semantic
similarity search in vectorstore.py.

The model is loaded once and reused across the app's lifetime - loading
it per-request would be slow and wasteful.
"""

from sentence_transformers import SentenceTransformer
from core.config import settings

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """
    Returns a cached instance of the embedding model, loading it from
    HuggingFace on first use. Subsequent calls reuse the same in-memory
    model instead of reloading it.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embeds a batch of texts into vectors.

    Args:
        texts: List of strings to embed (e.g. chunk texts).

    Returns:
        List of embedding vectors, one per input text, same order.
    """
    if not texts:
        return []

    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """
    Embeds a single query string (e.g. a user's question).
    Kept as a separate function from embed_texts for clarity at call
    sites, even though it delegates to the same underlying model.
    """
    return embed_texts([query])[0]


def get_embedding_dimension() -> int:
    """Returns the vector dimension produced by the current embedding model."""
    model = get_embedding_model()
    return model.get_sentence_embedding_dimension()