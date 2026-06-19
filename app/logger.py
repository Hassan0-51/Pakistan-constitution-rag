"""
JSONL run logger for RAG observability.

Every completed query-answer cycle is appended as a single JSON line to
logs/rag_runs.jsonl, including full scoring metadata for each retrieved chunk.

This file is the ground truth for offline evaluation and debugging.
"""

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from app.config import LOG_DIR

_LOG_FILE = LOG_DIR / "rag_runs.jsonl"


def _ensure_log_dir() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def to_log_record(
    query: str,
    results: List[Dict[str, Any]],
    context: str,
    answer: str,
    context_tokens: int,
) -> Dict[str, Any]:
    """
    Build a structured log record for a completed RAG run.

    Args:
        query:          The user's question.
        results:        Retrieved chunks from hybrid_retrieve().
        context:        Packed context string sent to the LLM.
        answer:         The LLM's generated answer.
        context_tokens: Approximate token count of the context.

    Returns:
        Dict ready to be serialized as a JSON line.
    """
    return {
        "timestamp_utc":        datetime.now(timezone.utc).isoformat(),
        "query":                query,
        "retrieved_count":      len(results),
        "context_tokens_est":   context_tokens,
        "top_results": [
            {
                "chunk_id":       r["metadata"].get("chunk_id"),
                "article_number": r["metadata"].get("article_number"),
                "article_title":  r["metadata"].get("article_title"),
                "page_start":     r["metadata"].get("page_start"),
                "page_end":       r["metadata"].get("page_end"),
                "final_score":    round(r["final_score"],    6),
                "semantic_sim":   round(r["semantic_sim"],   6),
                "keyword_score":  round(r["keyword_score"],  6),
                "article_boost":  round(r["article_boost"],  6),
                "distance":       round(r["distance"],        6),
            }
            for r in results
        ],
        "answer": answer,
    }


def append_log(record: Dict[str, Any]) -> None:
    """
    Append a log record to the JSONL log file (creates the file if needed).

    Args:
        record: Output of to_log_record().
    """
    _ensure_log_dir()
    with open(_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
