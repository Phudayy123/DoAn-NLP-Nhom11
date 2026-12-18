from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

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


class ChatTurn(BaseModel):
    """Một lượt hỏi–đáp trước đó (frontend gửi lại để hỏi tiếp)."""

    question: str = Field(default="", max_length=2000)
    answer: str = Field(default="", max_length=8000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    strategy: str = "recursive"
    mode: Mode = "hybrid"
    top_k: int = Field(default_factory=lambda: get_settings().default_top_k, ge=1, le=10)
    document_ids: list[int] | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    # None = theo cấu hình QUERY_REWRITE của máy chủ
    rewrite: bool | None = None

    @field_validator("query")
    @classmethod
    def _strip_query(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Câu hỏi không được để trống")
        return v

    @field_validator("history")
    @classmethod
    def _drop_empty_turns(cls, v: list[ChatTurn]) -> list[ChatTurn]:
        return [t for t in v if t.question.strip()]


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
    ordinal: int = 0  # thứ tự chunk trong tài liệu (0 = chunk đầu, thường chứa trang bìa)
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
    start_page: int | None = None
    end_page: int | None = None


class Timings(BaseModel):
    retrieval_ms: float
    embed_ms: float = 0.0  # mã hoá câu hỏi (gồm cả chờ tải model nếu model chưa sẵn sàng)
    search_ms: float = 0.0  # BM25 + FAISS + RRF + đọc DB
    rewrite_ms: float = 0.0  # viết lại câu hỏi bằng LLM (0 nếu không dùng / lấy từ cache)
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
    rewritten_query: str | None = None  # câu hỏi tự đủ nghĩa đã dùng để tìm (nếu khác câu gốc)
    keywords: str | None = None  # từ khoá LLM thêm cho BM25


class ChatResponse(SearchResponse):
    answer: str
    answer_mode: Literal["llm", "extractive"]
    citations: list[Citation]
    suggestions: list[str] = []  # câu hỏi gợi ý để hỏi tiếp, sinh theo câu hỏi và ngữ cảnh vừa rồi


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
