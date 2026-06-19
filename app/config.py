"""
Central configuration for the Pakistan Constitution RAG system.

All constants, paths, and environment variable loading live here.
Import from this module — never hardcode values elsewhere.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
OUTPUT_DIR: Path = BASE_DIR / "output"
CHROMA_DB_DIR: str = str(BASE_DIR / "chroma_db")
LOG_DIR: Path = BASE_DIR / "logs"

# Ensure directories exist at import time
OUTPUT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# ChromaDB
# ---------------------------------------------------------------------------

COLLECTION_NAME: str = "pakistan_constitution"

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384

# ---------------------------------------------------------------------------
# Chunking parameters
# ---------------------------------------------------------------------------

MAX_CHUNK_CHARS: int = 1200          # Hard character limit per chunk
MIN_CHARS_BEFORE_SPLIT: int = 350    # Minimum size before semantic split is allowed
SEMANTIC_SIMILARITY_THRESHOLD: float = 0.42  # Below this → start a new chunk

# ---------------------------------------------------------------------------
# Context packing (LLM token budget)
# ---------------------------------------------------------------------------

MAX_CONTEXT_TOKENS: int = 1200       # Approximate token budget for packed context

# ---------------------------------------------------------------------------
# LLM / OpenRouter
# ---------------------------------------------------------------------------

OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3-8b-instruct:free")

# ---------------------------------------------------------------------------
# Gemini (used only in check_environment script)
# ---------------------------------------------------------------------------

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ---------------------------------------------------------------------------
# Retrieval parameters
# ---------------------------------------------------------------------------

DEFAULT_RETRIEVE_TOP_K: int = 5       # Default results for /retrieve endpoint
DEFAULT_ASK_TOP_K: int = 8            # Default results for /ask endpoint
SEMANTIC_CANDIDATES: int = 12         # Broad candidate pool size (pre-rerank)
ARTICLE_FILTER_TOP_K: int = 5         # Focused article-specific lookup size

# Retrieval score weights (broad semantic search)
WEIGHT_SEMANTIC: float = 0.60
WEIGHT_KEYWORD: float = 0.25
WEIGHT_ARTICLE_BOOST: float = 0.15

# Retrieval score weights (article-filtered lookup)
WEIGHT_SEMANTIC_FILTERED: float = 0.55
WEIGHT_KEYWORD_FILTERED: float = 0.25
WEIGHT_ARTICLE_BOOST_FILTERED: float = 0.20
