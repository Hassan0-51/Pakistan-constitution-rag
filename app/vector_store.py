"""
ChromaDB vector store operations.

Provides three layers of abstraction:
  1. build_collection  — Create / rebuild from chunk dicts (run once in pipeline)
  2. get_collection    — Load existing collection (used by FastAPI at startup)
  3. query_collection  — Raw similarity search (used by retriever)
"""

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb import Collection

from app.config import CHROMA_DB_DIR, COLLECTION_NAME
from app.embeddings import embed_texts


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _client() -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client for the configured DB directory."""
    return chromadb.PersistentClient(path=CHROMA_DB_DIR)


# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------

def get_collection(name: str = COLLECTION_NAME) -> Collection:
    """
    Load an existing ChromaDB collection by name.

    Args:
        name: Collection name (default: COLLECTION_NAME from config).

    Returns:
        ChromaDB Collection object ready for querying.

    Raises:
        Exception: If the collection does not exist (ChromaDB raises internally).
    """
    return _client().get_collection(name=name)


def build_collection(
    chunks: List[Dict[str, Any]],
    name: str = COLLECTION_NAME,
    reset: bool = True,
) -> Collection:
    """
    Build (or rebuild) the ChromaDB vector store from a list of chunk dicts.

    This is a one-time pipeline operation. It encodes all chunks, wipes the
    previous DB (if reset=True), and writes the new embeddings.

    Args:
        chunks: Output of chunker.chunk_pages().
        name: ChromaDB collection name.
        reset: If True, delete the existing DB directory before writing.

    Returns:
        The populated ChromaDB Collection.
    """
    if reset and Path(CHROMA_DB_DIR).exists():
        shutil.rmtree(CHROMA_DB_DIR)

    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []

    for item in chunks:
        text = item.get("text", "").strip()
        if not text:
            continue

        ids.append(str(item["chunk_id"]))
        texts.append(text)
        metadatas.append({
            "chunk_id":      item["chunk_id"],
            "section_index": item["section_index"],
            "article_number": item["article_number"],
            "article_title":  item["article_title"],
            "page_start":    item["page_start"],
            "page_end":      item["page_end"],
            "part_index":    item["part_index"],
            "sentence_count": item["sentence_count"],
            "char_count":    item["char_count"],
            "chunk_type":    item["chunk_type"],
        })

    print(f"  Encoding {len(texts)} chunks with SentenceTransformer...")
    embeddings = embed_texts(texts, batch_size=32, show_progress=True)

    client = _client()
    collection = client.get_or_create_collection(name=name)

    print("  Writing embeddings to ChromaDB...")
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )

    print(f"  Done. Documents stored: {collection.count()}")
    return collection


# ---------------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------------

def query_collection(
    collection: Collection,
    query_embedding: List[float],
    n_results: int = 12,
    where: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run a nearest-neighbour similarity search on the collection.

    Args:
        collection: ChromaDB Collection object.
        query_embedding: L2-normalized query vector (from embed_query).
        n_results: Maximum number of results to return.
        where: Optional ChromaDB metadata filter dict
               (e.g. {"article_number": "25"}).

    Returns:
        Raw ChromaDB result dict containing:
            documents, metadatas, distances (all as nested lists).
    """
    kwargs: Dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    return collection.query(**kwargs)
