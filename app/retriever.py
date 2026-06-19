"""
Hybrid retrieval with re-ranking.

Combines three complementary signals into a single final score:
  1. Semantic similarity  — dense vector cosine similarity via ChromaDB
  2. Keyword overlap      — lightweight BM25-style token overlap
  3. Article boost        — exact / partial article-number match bonus

The retriever:
  a) Runs a broad semantic search (SEMANTIC_CANDIDATES results)
  b) Scores each candidate with the hybrid formula
  c) If the query mentions specific article numbers, runs a focused
     metadata-filtered lookup and merges / upgrades candidate scores
  d) Returns the top_k candidates sorted by final_score descending
"""

import re
from collections import Counter
from typing import Any, Dict, List

from app.config import (
    ARTICLE_FILTER_TOP_K,
    DEFAULT_RETRIEVE_TOP_K,
    SEMANTIC_CANDIDATES,
    WEIGHT_ARTICLE_BOOST,
    WEIGHT_ARTICLE_BOOST_FILTERED,
    WEIGHT_KEYWORD,
    WEIGHT_KEYWORD_FILTERED,
    WEIGHT_SEMANTIC,
    WEIGHT_SEMANTIC_FILTERED,
)
from app.embeddings import embed_query
from app.vector_store import query_collection

# ---------------------------------------------------------------------------
# Stopwords (domain-tuned)
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "is", "a", "an", "of", "to", "and", "or", "in", "on", "for",
    "with", "what", "which", "who", "whom", "when", "where", "why", "how",
    "does", "do", "did", "are", "was", "were", "be", "been", "being",
    "according", "state", "states", "constitution", "pakistan",
    "article", "articles",
}

# Matches "article 25", "art. 25", "article 62A", etc.
_ARTICLE_PATTERNS = [
    re.compile(r"\barticle\s+(\d+[A-Za-z]?)\b", re.IGNORECASE),
    re.compile(r"\bart\.?\s+(\d+[A-Za-z]?)\b", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def extract_article_numbers(query: str) -> List[str]:
    """
    Return a de-duplicated list of uppercase article numbers mentioned
    in the query string.

    Examples:
        "What does article 25 say?" → ["25"]
        "Compare art. 62A and article 63" → ["62A", "63"]
    """
    hits: List[str] = []
    for pat in _ARTICLE_PATTERNS:
        hits.extend(pat.findall(query))

    seen: set = set()
    out: List[str] = []
    for h in hits:
        h = h.upper()
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def _normalize_tokens(text: str) -> List[str]:
    """Tokenize and remove stopwords + single-character tokens."""
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def keyword_overlap_score(query: str, doc: str) -> float:
    """
    Compute the fraction of unique query tokens that appear in the document,
    weighted by term frequency (capped at document frequency).

    Returns a float in [0.0, 1.0].
    """
    q_tokens = _normalize_tokens(query)
    d_tokens = _normalize_tokens(doc)

    if not q_tokens or not d_tokens:
        return 0.0

    q_counts = Counter(q_tokens)
    d_counts = Counter(d_tokens)
    overlap = sum(min(qn, d_counts.get(tok, 0)) for tok, qn in q_counts.items())
    return overlap / max(1, len(set(q_tokens)))


def exact_article_boost(query: str, metadata: Dict[str, Any]) -> float:
    """
    Return a boost score based on whether the chunk's article number matches
    an article number explicitly mentioned in the query.

    Returns:
        1.0 — exact match
        0.5 — partial match (e.g. query says "62" and chunk is "62A")
        0.0 — no article mentioned, or no match
    """
    wanted = extract_article_numbers(query)
    if not wanted:
        return 0.0

    article = str(metadata.get("article_number", "")).upper()
    if article in wanted:
        return 1.0
    for w in wanted:
        if article.startswith(w):
            return 0.5
    return 0.0


def _sem_sim_from_distance(distance: float) -> float:
    """Convert ChromaDB L2 distance (smaller=better) to a [0, 1) similarity."""
    return 1.0 / (1.0 + float(distance))


def _final_score(
    sem_sim: float,
    kw: float,
    art_boost: float,
    filtered: bool = False,
) -> float:
    """Combine the three signals into a single ranking score."""
    if filtered:
        return (
            WEIGHT_SEMANTIC_FILTERED * sem_sim
            + WEIGHT_KEYWORD_FILTERED * kw
            + WEIGHT_ARTICLE_BOOST_FILTERED * art_boost
        )
    return (
        WEIGHT_SEMANTIC * sem_sim
        + WEIGHT_KEYWORD * kw
        + WEIGHT_ARTICLE_BOOST * art_boost
    )


# ---------------------------------------------------------------------------
# Hybrid retrieval
# ---------------------------------------------------------------------------

def hybrid_retrieve(
    collection,
    query: str,
    top_k: int = DEFAULT_RETRIEVE_TOP_K,
) -> List[Dict[str, Any]]:
    """
    Perform hybrid retrieval with re-ranking for a constitutional query.

    Pipeline:
      1. Embed the query.
      2. Broad semantic search → SEMANTIC_CANDIDATES raw candidates.
      3. Score each with hybrid formula (semantic + keyword + article boost).
      4. If specific article numbers are in the query, run a focused
         metadata-filtered query and merge / upgrade scores.
      5. Sort by final_score descending and return top_k.

    Args:
        collection: ChromaDB Collection (loaded at FastAPI startup).
        query: User's natural-language question.
        top_k: Number of results to return.

    Returns:
        List of result dicts, each containing:
            text, metadata, distance, semantic_sim,
            keyword_score, article_boost, final_score
    """
    query_vec = embed_query(query)

    # ── Step 1: Broad semantic search ────────────────────────────────────────
    raw = query_collection(collection, query_vec, n_results=SEMANTIC_CANDIDATES)

    docs  = raw.get("documents",  [[]])[0]
    metas = raw.get("metadatas",  [[]])[0]
    dists = raw.get("distances",  [[]])[0]

    candidates: Dict[str, Dict[str, Any]] = {}

    for doc, meta, dist in zip(docs, metas, dists):
        chunk_id = str(meta.get("chunk_id", hash(doc)))
        sem_sim  = _sem_sim_from_distance(dist)
        kw       = keyword_overlap_score(query, doc)
        art      = exact_article_boost(query, meta)

        candidates[chunk_id] = {
            "text":          doc,
            "metadata":      meta,
            "distance":      float(dist),
            "semantic_sim":  sem_sim,
            "keyword_score": kw,
            "article_boost": art,
            "final_score":   _final_score(sem_sim, kw, art),
        }

    # ── Step 2: Focused article-specific lookup (if applicable) ──────────────
    for art_num in extract_article_numbers(query):
        try:
            filtered_raw = query_collection(
                collection,
                query_vec,
                n_results=ARTICLE_FILTER_TOP_K,
                where={"article_number": art_num},
            )
            f_docs  = filtered_raw.get("documents",  [[]])[0]
            f_metas = filtered_raw.get("metadatas",  [[]])[0]
            f_dists = filtered_raw.get("distances",  [[]])[0]

            for doc, meta, dist in zip(f_docs, f_metas, f_dists):
                chunk_id = str(meta.get("chunk_id", hash(doc)))
                sem_sim  = _sem_sim_from_distance(dist)
                kw       = keyword_overlap_score(query, doc)
                art      = exact_article_boost(query, meta)
                score    = _final_score(sem_sim, kw, art, filtered=True)

                prev = candidates.get(chunk_id)
                if prev is None or score > prev["final_score"]:
                    candidates[chunk_id] = {
                        "text":          doc,
                        "metadata":      meta,
                        "distance":      float(dist),
                        "semantic_sim":  sem_sim,
                        "keyword_score": kw,
                        "article_boost": art,
                        "final_score":   score,
                    }

        except Exception:
            # Metadata filtering may fail in older Chroma versions — degrade
            # gracefully to semantic-only results.
            pass

    ranked = sorted(candidates.values(), key=lambda x: x["final_score"], reverse=True)
    return ranked[:top_k]
