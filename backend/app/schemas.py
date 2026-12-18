from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import get_settings

# rerank = hybrid lấy rộng rồi xếp hạng lại bằng cross-encoder
Mode = Literal["hybrid", "semantic", "bm25", "rerank"]


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    course: str | None = None
    author: str | None = None
    year: int | None = None
    filename: str
    num_pages: int
    status: str
    error: str | None = None
    created_at: datetime


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    strategy: str = "recursive"
    mode: Mode = "hybrid"
    top_k: int = Field(default_factory=lambda: get_settings().default_top_k, ge=1, le=10)
    document_ids: list[int] | None = None


class ChatRequest(SearchRequest):
    pass


class ChunkHit(BaseModel):
    chunk_id: int
    text: str
    document_id: int
    document_title: str
    source: str
    page: int
    start_page: int
    end_page: int
    section: str | None = None
    strategy: str
    score: float
    bm25_rank: int | None = None
    faiss_rank: int | None = None


class Citation(BaseModel):
    ref: int
    chunk_id: int
    document_title: str
    source: str
    section: str | None = None
    page: int


class Timings(BaseModel):
    retrieval_ms: float
    llm_ms: float = 0.0
    total_ms: float


class SearchResponse(BaseModel):
    query: str
    strategy: str
    mode: Mode
    top_k: int
    hits: list[ChunkHit]
    context_tokens: int
    timings: Timings


class ChatResponse(SearchResponse):
    answer: str
    answer_mode: Literal["llm", "extractive"]
    citations: list[Citation]


class StrategyStats(BaseModel):
    strategy: str
    num_chunks: int
    avg_chars: float
    min_chars: int
    max_chars: int


class StatsResponse(BaseModel):
    num_documents: int
    num_pages: int
    strategies: list[StrategyStats]
    avg_retrieval_ms: float | None = None
    avg_context_tokens: float | None = None
    num_queries: int
