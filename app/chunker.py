"""
Structure-aware + semantic text chunking for constitutional documents.

Strategy:
  1. Parse extracted pages into article-level sections using regex patterns
     that match article headers (e.g. "25. Equality of citizens").
  2. Within each article, split text into sentence-level units.
  3. Use a semantic packing algorithm to group sentences into final chunks,
     respecting a character budget and cosine-similarity threshold.

This produces chunks that are both legally meaningful (article-aligned)
and semantically coherent (sentence-grouped).
"""

import re
from typing import List, Dict, Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import (
    EMBEDDING_MODEL_NAME,
    MAX_CHUNK_CHARS,
    MIN_CHARS_BEFORE_SPLIT,
    SEMANTIC_SIMILARITY_THRESHOLD,
)

# Matches article headers such as "1. ", "62A. ", "125B. "
_ARTICLE_START_RE = re.compile(
    r"^\s*(?P<num>\d{1,3}[A-Za-z]?)\.\s+(?P<title>.+)$"
)


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize text: fix hyphenated breaks, collapse whitespace."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Noise and TOC detection
# ---------------------------------------------------------------------------

def _is_toc_line(line: str) -> bool:
    """Detect table-of-contents lines (rows of dots + page number)."""
    return "......" in line or bool(re.search(r"\.{5,}\s*\d+\s*$", line))


def _is_noise_line(line: str) -> bool:
    """Return True for lines that carry no useful content."""
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.upper() == "CONSTITUTION OF PAKISTAN":
        return True
    if re.fullmatch(r"\d{1,4}", stripped):   # lone page numbers
        return True
    return _is_toc_line(stripped)


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def split_into_sentences(text: str) -> List[str]:
    """
    Split article text into sentence-level units using punctuation boundaries.

    Splits at sentence-ending punctuation (. ; :) followed by whitespace and an
    uppercase letter or digit, which is a reliable proxy for sentence boundaries
    in legal text without a full NLP pipeline.
    """
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.;:])\s+(?=[A-Z0-9(])", text)
    cleaned = [p.strip() for p in parts if p.strip()]
    return cleaned if cleaned else [text]


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Article-level parsing
# ---------------------------------------------------------------------------

def parse_articles_from_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Identify article boundaries from a list of extracted page dicts.

    Each article is returned as a dict with keys:
        article_number (str), article_title (str),
        page_start (int), page_end (int), text (str)

    Lines before the first detected article are grouped under "PREFACE".

    Args:
        pages: Output of document_loader.load_document().

    Returns:
        List of article dicts, ordered as they appear in the document.
    """
    articles: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for page_obj in pages:
        page_num = page_obj.get("page")
        raw_text = clean_text(page_obj.get("text", ""))
        if not raw_text:
            continue

        for line in raw_text.split("\n"):
            line = clean_text(line)
            if _is_noise_line(line):
                continue

            m = _ARTICLE_START_RE.match(line)

            if m:
                article_num = m.group("num")
                title = m.group("title").strip()

                # Save previous article when number changes
                if current is not None and current["article_number"] != article_num:
                    articles.append(current)
                    current = None

                if current is None:
                    current = {
                        "article_number": article_num,
                        "article_title": title,
                        "page_start": page_num,
                        "page_end": page_num,
                        "text": line + "\n",
                    }
                else:
                    current["text"] += line + "\n"
                    current["page_end"] = page_num
            else:
                if current is None:
                    current = {
                        "article_number": "PREFACE",
                        "article_title": "Preface / Preamble",
                        "page_start": page_num,
                        "page_end": page_num,
                        "text": line + "\n",
                    }
                else:
                    current["text"] += line + "\n"
                    current["page_end"] = page_num

    if current and current["text"].strip():
        articles.append(current)

    return articles


# ---------------------------------------------------------------------------
# Semantic sentence packing
# ---------------------------------------------------------------------------

def _semantic_pack(
    units: List[str],
    embeddings: np.ndarray,
) -> List[List[str]]:
    """
    Group sentence units into chunks using character budget + semantic similarity.

    A new chunk is started when:
      - Adding the next sentence would exceed MAX_CHUNK_CHARS, OR
      - The cosine similarity between the running centroid and the next sentence
        falls below SEMANTIC_SIMILARITY_THRESHOLD AND the current chunk already
        has MIN_CHARS_BEFORE_SPLIT characters.

    Args:
        units: List of sentence strings.
        embeddings: L2-normalized embedding matrix, shape (len(units), dim).

    Returns:
        List of sentence groups; each group becomes one chunk.
    """
    if not units:
        return []

    chunks: List[List[str]] = []
    current_units = [units[0]]
    current_vecs = [embeddings[0]]
    current_chars = len(units[0])

    for i in range(1, len(units)):
        unit = units[i]
        vec = embeddings[i]

        centroid = np.mean(np.array(current_vecs), axis=0)
        sim = _cosine_sim(centroid, vec)

        would_exceed = current_chars + len(unit) + 1 > MAX_CHUNK_CHARS
        can_split = current_chars >= MIN_CHARS_BEFORE_SPLIT
        low_sim = sim < SEMANTIC_SIMILARITY_THRESHOLD

        if (would_exceed or (low_sim and can_split)) and current_units:
            chunks.append(current_units)
            current_units = [unit]
            current_vecs = [vec]
            current_chars = len(unit)
        else:
            current_units.append(unit)
            current_vecs.append(vec)
            current_chars += len(unit) + 1

    if current_units:
        chunks.append(current_units)

    return chunks


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def chunk_pages(
    pages: List[Dict[str, Any]],
    model: Optional[SentenceTransformer] = None,
) -> List[Dict[str, Any]]:
    """
    Convert extracted document pages into semantic chunks ready for indexing.

    Args:
        pages: Output of document_loader.load_document().
        model: Optional pre-loaded SentenceTransformer. Loaded from config if None.

    Returns:
        List of chunk dicts, each containing:
            chunk_id, section_index, article_number, article_title,
            page_start, page_end, part_index, sentence_count,
            char_count, chunk_type, text
    """
    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    articles = parse_articles_from_pages(pages)
    chunks: List[Dict[str, Any]] = []
    chunk_id = 1

    for section_index, article in enumerate(articles, start=1):
        article_text = clean_text(article["text"])
        if not article_text:
            continue

        units = split_into_sentences(article_text)
        if not units:
            continue

        unit_embeddings = model.encode(
            units,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        grouped = _semantic_pack(units, np.array(unit_embeddings))

        for part_index, group in enumerate(grouped, start=1):
            chunk_text = " ".join(group).strip()
            if not chunk_text:
                continue

            chunks.append({
                "chunk_id": chunk_id,
                "section_index": section_index,
                "article_number": article["article_number"],
                "article_title": article.get("article_title", ""),
                "page_start": article["page_start"],
                "page_end": article["page_end"],
                "part_index": part_index,
                "sentence_count": len(group),
                "char_count": len(chunk_text),
                "chunk_type": "structure+semantic",
                "text": chunk_text,
            })
            chunk_id += 1

    return chunks
