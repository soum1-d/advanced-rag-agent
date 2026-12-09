"""Pydantic v2 domain schemas for ingestion, retrieval, and chat."""

from typing import Literal

from pydantic import BaseModel, Field


class RAGChunksAndSrc(BaseModel):
    """Parsed document chunks paired with optional source identifier."""

    chunks: list[str]
    source_id: str | None = None


class RAGUpsertResult(BaseModel):
    """Result returned after upserting vectors for a document generation."""

    ingested: int
    doc_id: str = ""
    generation_id: str = ""


class RetrievedChunk(BaseModel):
    """Single retrieved chunk with provenance and calibrated score."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    page_number: int | None = None
    page_span: str | None = None
    section_heading: str | None = None
    score: float = 0.0


class RAGSearchResult(BaseModel):
    """Result returned by hybrid search + optional reranking."""

    contexts: list[str]
    sources: list[str]
    chunks: list[RetrievedChunk] = Field(default_factory=list)


class RAGQueryResult(BaseModel):
    """Final grounded answer payload."""

    answer: str
    sources: list[str]
    num_contexts: int
    citations: list[RetrievedChunk] = Field(default_factory=list)
    abstained: bool = False


class ChatMessage(BaseModel):
    """Single conversational turn."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Interactive chat request validated at the FastAPI boundary."""

    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    doc_ids: list[str] | None = None
    history: list[ChatMessage] = Field(default_factory=list)
