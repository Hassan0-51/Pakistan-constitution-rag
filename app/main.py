"""
Pakistan Constitution RAG — FastAPI Application

Startup:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Endpoints:
    GET  /              → redirect to /docs
    GET  /health        → system status
    GET  /stats         → collection statistics
    POST /retrieve      → retrieval-only (no LLM)
    POST /ask           → full RAG answer
"""

import os
import sys

# Reconfigure stdout/stderr for Unicode support on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from contextlib import asynccontextmanager
from typing import Any, Optional

import chromadb
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

from app.answer_generator import get_llm_client, synthesize_answer
from app.config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    OPENROUTER_MODEL,
)
from app.embeddings import get_embedder
from app.logger import append_log, to_log_record
from app.models import (
    AskRequest,
    AskResponse,
    ChunkResult,
    HealthResponse,
    RetrieveRequest,
    RetrieveResponse,
    StatsResponse,
)
from app.retriever import hybrid_retrieve

# ---------------------------------------------------------------------------
# Application state (loaded once at startup, shared across requests)
# ---------------------------------------------------------------------------

class _AppState:
    collection: Any = None
    llm: Optional[OpenAI] = None
    ready: bool = False


_state = _AppState()


# ---------------------------------------------------------------------------
# Lifespan — load heavy resources once
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load embedding model, ChromaDB collection, and LLM client at startup."""
    print("[STARTUP] Starting Pakistan Constitution RAG API...")

    # Warm up embedding model (cached singleton)
    print("  Loading embedding model...")
    get_embedder()

    # Connect to ChromaDB
    print("  Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    _state.collection = client.get_collection(name=COLLECTION_NAME)

    # Initialize LLM client
    print("  Initializing LLM client...")
    _state.llm = get_llm_client()

    _state.ready = True
    doc_count = _state.collection.count()
    print(f"[READY] API ready - {doc_count} constitutional chunks indexed.")

    yield

    _state.ready = False
    print("[SHUTDOWN] API shutting down.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Pakistan Constitution RAG API",
    version="1.0.0",
    description=(
        "Retrieval-Augmented Generation system for the Constitution of Pakistan. "
        "Provides hybrid structure-aware retrieval and LLM-grounded legal answers."
    ),
    contact={
        "name": "Pakistan Constitution RAG",
    },
    license_info={
        "name": "MIT",
    },
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------

_FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/frontend", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")


# ---------------------------------------------------------------------------
# Helper: format retrieval results for API responses
# ---------------------------------------------------------------------------

def _format_results(results: list) -> list[ChunkResult]:
    out = []
    for r in results:
        meta = r["metadata"]
        out.append(ChunkResult(
            article_number  = meta.get("article_number"),
            article_title   = meta.get("article_title"),
            page_start      = meta.get("page_start"),
            page_end        = meta.get("page_end"),
            chunk_id        = meta.get("chunk_id"),
            part_index      = meta.get("part_index"),
            sentence_count  = meta.get("sentence_count"),
            char_count      = meta.get("char_count"),
            final_score     = r["final_score"],
            semantic_sim    = r["semantic_sim"],
            keyword_score   = r["keyword_score"],
            article_boost   = r["article_boost"],
            distance        = r["distance"],
            text_preview    = r["text"][:500],
        ))
    return out


def _check_ready():
    if not _state.ready or _state.collection is None:
        raise HTTPException(status_code=503, detail="Service not ready. Try again in a moment.")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    """Redirect root to the web frontend."""
    return RedirectResponse(url="/frontend/index.html")


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
def health():
    """Return system readiness and loaded model information."""
    if not _state.ready or _state.collection is None:
        return HealthResponse(status="not_ready", version="1.0.0")

    return HealthResponse(
        status          = "ready",
        documents       = _state.collection.count(),
        embedding_model = EMBEDDING_MODEL_NAME,
        llm_model       = OPENROUTER_MODEL,
        version         = "1.0.0",
    )


@app.get(
    "/stats",
    response_model=StatsResponse,
    summary="Collection statistics",
    tags=["System"],
)
def stats():
    """Return detailed statistics about the vector store collection."""
    _check_ready()
    return StatsResponse(
        total_documents = _state.collection.count(),
        collection_name = COLLECTION_NAME,
        embedding_model = EMBEDDING_MODEL_NAME,
        llm_model       = OPENROUTER_MODEL,
    )


@app.post(
    "/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve relevant constitutional chunks",
    tags=["RAG"],
)
def retrieve(req: RetrieveRequest):
    """
    Run hybrid retrieval against the constitution vector store.

    Returns the top-k most relevant chunks with full scoring breakdown.
    Does **not** call the LLM — use this mode to inspect what the system
    would pass to the generator.
    """
    _check_ready()

    results = hybrid_retrieve(
        collection = _state.collection,
        query      = req.question,
        top_k      = req.top_k,
    )

    return RetrieveResponse(
        question        = req.question,
        retrieved_count = len(results),
        results         = _format_results(results),
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a constitutional question (full RAG)",
    tags=["RAG"],
)
def ask(req: AskRequest):
    """
    Full RAG pipeline: retrieve relevant chunks, pack context, and generate a
    grounded legal answer using the configured LLM.

    The answer is strictly sourced from the retrieved constitutional text —
    the LLM is instructed never to fabricate legal provisions.
    """
    _check_ready()

    results = hybrid_retrieve(
        collection = _state.collection,
        query      = req.question,
        top_k      = req.top_k,
    )

    synthesis = synthesize_answer(
        question = req.question,
        results  = results,
        llm      = _state.llm,
    )

    # Log the run for observability
    record = to_log_record(
        query          = req.question,
        results        = results,
        context        = synthesis["context"],
        answer         = synthesis["answer"],
        context_tokens = synthesis["context_tokens_est"],
    )
    append_log(record)

    return AskResponse(
        question          = req.question,
        answer            = synthesis["answer"],
        retrieved_count   = len(results),
        context_tokens_est = synthesis["context_tokens_est"],
        results           = _format_results(results),
        context           = synthesis["context"] if req.return_context else None,
    )
