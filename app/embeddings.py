"""
Vector embedding utilities.

Wraps SentenceTransformer with:
  - A process-level singleton (model loaded once, reused forever)
  - Convenience functions for batch and single-query embedding
"""

from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL_NAME

# Process-level singleton — avoids re-loading the model on every call.
_model: Optional[SentenceTransformer] = None


def get_embedder() -> SentenceTransformer:
    """
    Return the shared SentenceTransformer instance, loading it on first call.

    The model is kept in memory for the lifetime of the process, which is the
    correct behaviour for a long-running FastAPI server.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(
    texts: List[str],
    batch_size: int = 32,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Embed a list of strings into L2-normalized vectors.

    Args:
        texts: Strings to embed.
        batch_size: Sentences processed per GPU/CPU batch.
        show_progress: Show tqdm progress bar (useful for long pipelines).

    Returns:
        numpy array of shape (len(texts), embedding_dim), L2-normalized.
    """
    model = get_embedder()
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
    )


def embed_query(query: str) -> List[float]:
    """
    Embed a single query string for similarity search.

    Returns a flat Python list (required by ChromaDB's query API).

    Args:
        query: The user's question or search string.

    Returns:
        L2-normalized embedding vector as a list of floats.
    """
    model = get_embedder()
    vector: np.ndarray = model.encode([query], normalize_embeddings=True)[0]
    return vector.tolist()
