"""
Pydantic request and response models for the FastAPI application.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class RetrieveRequest(BaseModel):
    """Request body for the /retrieve endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The legal question or keyword query to retrieve chunks for.",
        examples=["What are the fundamental rights of citizens?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve.",
    )


class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The legal question to answer using constitutional context.",
        examples=["What does Article 25 say about equality of citizens?"],
    )
    top_k: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Number of chunks to retrieve before answer synthesis.",
    )
    return_context: bool = Field(
        default=False,
        description="If true, include the packed context string in the response.",
    )


# ---------------------------------------------------------------------------
# Shared sub-models
# ---------------------------------------------------------------------------

class ChunkResult(BaseModel):
    """A single retrieved chunk with its metadata and scoring breakdown."""

    article_number: Optional[str] = None
    article_title: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    chunk_id: Optional[int] = None
    part_index: Optional[int] = None
    sentence_count: Optional[int] = None
    char_count: Optional[int] = None
    final_score: float
    semantic_sim: float
    keyword_score: float
    article_boost: float
    distance: float
    text_preview: str = Field(description="First 500 characters of the chunk text.")


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class RetrieveResponse(BaseModel):
    """Response from the /retrieve endpoint."""

    question: str
    retrieved_count: int
    results: List[ChunkResult]


class AskResponse(BaseModel):
    """Response from the /ask endpoint."""

    question: str
    answer: str
    retrieved_count: int
    context_tokens_est: int
    results: List[ChunkResult]
    context: Optional[str] = Field(
        default=None,
        description="Packed context string (only present if return_context=true).",
    )


class HealthResponse(BaseModel):
    """Response from the /health endpoint."""

    status: str
    documents: Optional[int] = None
    embedding_model: Optional[str] = None
    llm_model: Optional[str] = None
    version: str = "1.0.0"


class StatsResponse(BaseModel):
    """Response from the /stats endpoint."""

    total_documents: int
    collection_name: str
    embedding_model: str
    llm_model: str
