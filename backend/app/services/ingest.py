"""Pipeline ingest: PDF → làm sạch → chunking → embedding → FAISS/BM25."""
from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import SessionLocal
from ..models import Chunk, Document
from ..state import state
from .chunking import build_corpus, chunk_corpus
from .embedding import get_embedder
from .pdf_loader import load_pdf_pages

log = logging.getLogger(__name__)


def purge_chunks(db: Session, doc_id: int) -> None:
    """Xoá chunk của tài liệu khỏi DB rồi khỏi FAISS/BM25."""
    rows = db.execute(select(Chunk.id, Chunk.strategy).where(Chunk.document_id == doc_id)).all()
    by_strategy: dict[str, list[int]] = {}
    for cid, strategy in rows:
        by_strategy.setdefault(strategy, []).append(cid)
    db.execute(delete(Chunk).where(Chunk.document_id == doc_id))
    db.commit()
    for strategy, ids in by_strategy.items():
        state.store.remove_chunks(db, strategy, ids)


def ingest_document(doc_id: int) -> None:
    """Chạy trong BackgroundTasks; tự quản lý session và trạng thái tài liệu."""
    s = get_settings()
    db = SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            return
        purge_chunks(db, doc_id)  # an toàn cho cả reindex

        pages = load_pdf_pages(Path(doc.stored_path))
        doc.num_pages = len(pages)
        corpus = build_corpus(pages)

        prepared: list[tuple[str, list[Chunk]]] = []
        for strategy in s.strategies:
            drafts = chunk_corpus(corpus, strategy, s.chunk_size, s.chunk_overlap)
            rows = [
                Chunk(
                    document_id=doc_id,
                    strategy=strategy,
                    ordinal=d.ordinal,
                    text=d.text,
                    page=d.page,
                    start_page=d.start_page,
                    end_page=d.end_page,
                    section=d.section,
                    char_len=d.char_len,
                )
                for d in drafts
            ]
            db.add_all(rows)
            prepared.append((strategy, rows))
        db.commit()

        embedder = get_embedder()
        for strategy, rows in prepared:
            vecs = embedder.encode_passages([r.text for r in rows])  # ngoài lock: không chặn truy vấn
            state.store.add_chunks(db, strategy, [(r.id, doc_id, r.text) for r in rows], vecs)

        doc.status, doc.error = "ready", None
        db.commit()
        log.info("Ingest xong document %s (%s trang)", doc_id, doc.num_pages)
    except Exception as exc:  # noqa: BLE001
        log.exception("Ingest thất bại document %s", doc_id)
        db.rollback()
        try:
            purge_chunks(db, doc_id)
            doc = db.get(Document, doc_id)
            if doc is not None:
                doc.status, doc.error = "failed", str(exc)[:500]
                db.commit()
        except Exception:  # noqa: BLE001
            log.exception("Dọn dẹp sau lỗi ingest cũng thất bại")
    finally:
        db.close()
