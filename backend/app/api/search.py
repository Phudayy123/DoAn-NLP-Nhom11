from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import QueryLog
from ..schemas import ChatRequest, ChatResponse, SearchRequest, SearchResponse, Timings
from ..state import state

router = APIRouter(tags=["retrieval"])


def _check_strategy(strategy: str) -> None:
    if strategy not in get_settings().strategies:
        raise HTTPException(422, f"strategy phải thuộc {get_settings().strategies}")


def _log(db: Session, req: SearchRequest, ms: float, tokens: int, ids: list[int], answered: bool) -> None:
    db.add(
        QueryLog(
            query=req.query[:2000],
            mode=req.mode,
            strategy=req.strategy,
            top_k=req.top_k,
            latency_ms=ms,
            context_tokens=tokens,
            chunk_ids=ids,
            answered=answered,
        )
    )
    db.commit()


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, db: Session = Depends(get_db)):
    """Chỉ truy xuất Top-K đoạn liên quan (không gọi LLM)."""
    _check_strategy(req.strategy)
    res = state.retriever.search(db, req.query, req.strategy, req.mode, req.top_k, req.document_ids)
    _log(db, req, res.retrieval_ms, res.context_tokens, [h.chunk_id for h in res.hits], False)
    return SearchResponse(
        query=req.query,
        strategy=req.strategy,
        mode=req.mode,
        top_k=req.top_k,
        hits=res.hits,
        context_tokens=res.context_tokens,
        timings=Timings(retrieval_ms=res.retrieval_ms, total_ms=res.retrieval_ms),
    )


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, db: Session = Depends(get_db)):
    _check_strategy(req.strategy)
    t0 = time.perf_counter()
    res = state.retriever.search(db, req.query, req.strategy, req.mode, req.top_k, req.document_ids)
    answer, answer_mode, citations, llm_ms = state.generator.answer(req.query, res.hits)
    total = round((time.perf_counter() - t0) * 1000, 2)
    _log(db, req, res.retrieval_ms, res.context_tokens, [h.chunk_id for h in res.hits], answer_mode == "llm")
    return ChatResponse(
        query=req.query,
        strategy=req.strategy,
        mode=req.mode,
        top_k=req.top_k,
        hits=res.hits,
        context_tokens=res.context_tokens,
        timings=Timings(retrieval_ms=res.retrieval_ms, llm_ms=llm_ms, total_ms=total),
        answer=answer,
        answer_mode=answer_mode,
        citations=citations,
    )
