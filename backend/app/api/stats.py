from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Chunk, Document, QueryLog
from ..schemas import StatsResponse, StrategyStats

router = APIRouter(prefix="/stats", tags=["stats"])


@router.get("", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    num_docs, num_pages = db.execute(
        select(func.count(Document.id), func.coalesce(func.sum(Document.num_pages), 0)).where(
            Document.status == "ready"
        )
    ).one()
    rows = db.execute(
        select(
            Chunk.strategy,
            func.count(Chunk.id),
            func.avg(Chunk.char_len),
            func.min(Chunk.char_len),
            func.max(Chunk.char_len),
        )
        .join(Document, Document.id == Chunk.document_id)
        .where(Document.status == "ready")  # bỏ chunk của tài liệu đang xử lý/lỗi
        .group_by(Chunk.strategy)
    ).all()
    q = db.execute(
        select(func.count(QueryLog.id), func.avg(QueryLog.latency_ms), func.avg(QueryLog.context_tokens))
    ).one()
    return StatsResponse(
        num_documents=num_docs,
        num_pages=int(num_pages),
        strategies=[
            StrategyStats(
                strategy=s, num_chunks=n, avg_chars=round(float(a or 0), 1), min_chars=int(mn or 0), max_chars=int(mx or 0)
            )
            for s, n, a, mn, mx in rows
        ],
        num_queries=q[0],
        avg_retrieval_ms=round(float(q[1]), 2) if q[1] is not None else None,
        avg_context_tokens=round(float(q[2]), 1) if q[2] is not None else None,
    )


@router.get("/queries")
def recent_queries(limit: int = Query(default=20, ge=1, le=200), db: Session = Depends(get_db)):
    rows = db.scalars(select(QueryLog).order_by(QueryLog.id.desc()).limit(limit)).all()
    return [
        {
            "id": r.id,
            "query": r.query,
            "mode": r.mode,
            "strategy": r.strategy,
            "top_k": r.top_k,
            "latency_ms": r.latency_ms,
            "context_tokens": r.context_tokens,
            "created_at": r.created_at,
        }
        for r in rows
    ]
