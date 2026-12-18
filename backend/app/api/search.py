from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import QueryLog
from ..schemas import ChatRequest, ChatResponse, SearchRequest, SearchResponse, Timings
from ..services.query_rewrite import QueryPlan
from ..services.retrieval import RerankUnavailable
from ..state import state

router = APIRouter(tags=["retrieval"])


def _check_strategy(strategy: str) -> None:
    if strategy not in get_settings().strategies:
        raise HTTPException(422, f"strategy phải thuộc {get_settings().strategies}")


def _retrieve(db: Session, req: SearchRequest):
    _check_strategy(req.strategy)
    # Hỏi tiếp / viết lại câu hỏi: tối đa một lần gọi LLM, kết quả được cache cho request cùng câu hỏi
    plan: QueryPlan = state.rewriter.plan(req.query, req.history, req.rewrite)
    try:
        res = state.retriever.search(
            db,
            plan.rewritten or req.query,
            req.strategy,
            req.mode,
            req.top_k,
            req.document_ids,
            bm25_query=plan.bm25_query,
            semantic_query=plan.semantic_query,
        )
    except RerankUnavailable as exc:
        raise HTTPException(422, str(exc)) from exc
    return plan, res


def _timings(plan: QueryPlan, res, total: float, llm_ms: float = 0.0) -> Timings:
    return Timings(
        retrieval_ms=res.retrieval_ms,
        embed_ms=res.embed_ms,
        search_ms=res.search_ms,
        rewrite_ms=plan.rewrite_ms,
        llm_ms=llm_ms,
        total_ms=total,
    )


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
    """Chỉ truy xuất Top-K đoạn liên quan (không gọi LLM để trả lời)."""
    t0 = time.perf_counter()
    plan, res = _retrieve(db, req)
    total = round((time.perf_counter() - t0) * 1000, 2)
    _log(db, req, res.retrieval_ms, res.context_tokens, [h.chunk_id for h in res.hits], False)
    return SearchResponse(
        query=req.query,
        strategy=req.strategy,
        mode=req.mode,
        top_k=req.top_k,
        hits=res.hits,
        context_tokens=res.context_tokens,
        timings=_timings(plan, res, total),
        rewritten_query=plan.rewritten,
        keywords=plan.keywords,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    plan, res = _retrieve(db, req)
    history = req.history[-get_settings().history_turns :] if get_settings().history_turns > 0 else []
    answer, answer_mode, citations, llm_ms, suggestions = state.generator.answer(
        req.query, res.hits, history=history, standalone=plan.rewritten
    )
    total = round((time.perf_counter() - t0) * 1000, 2)
    _log(db, req, res.retrieval_ms, res.context_tokens, [h.chunk_id for h in res.hits], answer_mode == "llm")
    return ChatResponse(
        query=req.query,
        strategy=req.strategy,
        mode=req.mode,
        top_k=req.top_k,
        hits=res.hits,
        context_tokens=res.context_tokens,
        timings=_timings(plan, res, total, llm_ms),
        rewritten_query=plan.rewritten,
        keywords=plan.keywords,
        answer=answer,
        answer_mode=answer_mode,
        citations=citations,
        suggestions=suggestions,
    )
