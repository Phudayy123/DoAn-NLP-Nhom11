"""Retrieval: BM25 top-N + FAISS top-N → RRF → (tuỳ chọn) rerank cross-encoder → top-K chunk."""
from __future__ import annotations

import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings
from ..models import Chunk, Document
from ..schemas import ChunkHit
from .embedding import Embedder
from .fusion import estimate_tokens, rrf_fuse, select_diverse
from .index_store import IndexStore
from .reranker import Reranker


class RerankUnavailable(RuntimeError):
    pass


@dataclass
class RetrievalResult:
    hits: list[ChunkHit]
    retrieval_ms: float
    context_tokens: int
    embed_ms: float = 0.0
    search_ms: float = 0.0


class Retriever:
    def __init__(
        self,
        settings: Settings,
        store: IndexStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
    ):
        self.s = settings
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    @property
    def rerank_enabled(self) -> bool:
        return self.reranker is not None and self.reranker.enabled

    def search(
        self,
        db: Session,
        query: str,
        strategy: str,
        mode: str,
        top_k: int,
        document_ids: list[int] | None = None,
        bm25_query: str | None = None,
        semantic_query: str | None = None,
    ) -> RetrievalResult:
        """bm25_query / semantic_query: truy vấn riêng cho từng nhánh (sau khi viết lại câu hỏi);
        mặc định dùng `query`. Reranker luôn chấm theo `query`."""
        bm25_query = bm25_query or query
        semantic_query = semantic_query or query
        if mode == "rerank" and not self.rerank_enabled:
            raise RerankUnavailable("Chưa cấu hình RERANKER_MODEL nên không dùng được mode 'rerank'")
        t0 = time.perf_counter()
        n = max(self.s.candidates_n, top_k)
        if mode == "rerank":
            n = max(self.s.rerank_candidates, top_k)
        doc_ids = set(document_ids) if document_ids else None

        bm25_res: list[tuple[int, float]] = []
        faiss_res: list[tuple[int, float]] = []
        embed_ms = 0.0
        if mode in ("hybrid", "bm25", "rerank"):
            bm25_res = self.store.search_bm25(strategy, bm25_query, n, doc_ids)
        if mode in ("hybrid", "semantic", "rerank"):
            idx = self.store.get(strategy)
            if idx is not None and idx.faiss is not None and idx.faiss.ntotal > 0:
                te = time.perf_counter()
                qvec = self.embedder.encode_query(semantic_query)
                embed_ms = (time.perf_counter() - te) * 1000
                faiss_res = self.store.search_faiss(strategy, qvec, n, doc_ids)

        bm25_rank = {cid: r for r, (cid, _) in enumerate(bm25_res, start=1)}
        faiss_rank = {cid: r for r, (cid, _) in enumerate(faiss_res, start=1)}

        if mode in ("hybrid", "rerank"):
            ranked = rrf_fuse(
                [[c for c, _ in bm25_res], [c for c, _ in faiss_res]],
                self.s.rrf_k,
                [self.s.rrf_w_bm25, self.s.rrf_w_semantic],
            )
        elif mode == "bm25":
            ranked = bm25_res
        else:
            ranked = faiss_res
        if mode == "rerank":
            ranked = ranked[:n]

        # Lấy dư rồi mới cắt top-K: chunk của tài liệu chưa sẵn sàng/vừa xoá bị loại không làm thiếu kết quả
        hits = self._materialize(db, ranked, strategy, bm25_rank, faiss_rank)
        if self.s.cover_penalty != 1.0:
            # Chunk đầu tài liệu chứa trang bìa: tên chủ đề rất gần câu hỏi nên hay bị xếp cao nhầm
            for h in hits:
                if h.ordinal == 0:
                    h.score = round(h.score * self.s.cover_penalty, 6)
            hits.sort(key=lambda h: h.score, reverse=True)  # sort ổn định: giữ thứ tự khi bằng điểm
        if mode == "rerank" and hits:
            scores = self.reranker.score(query, [h.text for h in hits])
            for h, sc in zip(hits, scores):
                h.score = round(sc, 6)
            hits.sort(key=lambda h: h.score, reverse=True)
        keep = select_diverse(
            [(h.document_id, h.start_page, h.end_page) for h in hits], top_k, self.s.dedup_overlap
        )
        hits = [hits[i] for i in keep]
        ms = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            hits=hits,
            retrieval_ms=round(ms, 2),
            context_tokens=sum(estimate_tokens(h.text) for h in hits),
            embed_ms=round(embed_ms, 2),
            search_ms=round(ms - embed_ms, 2),
        )

    @staticmethod
    def _materialize(db, ranked, strategy, bm25_rank, faiss_rank) -> list[ChunkHit]:
        if not ranked:
            return []
        ids = [cid for cid, _ in ranked]
        rows = db.execute(
            select(Chunk, Document.title, Document.filename)
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.id.in_(ids), Document.status == "ready")
        ).all()
        by_id = {c.id: (c, title, fname) for c, title, fname in rows}
        hits: list[ChunkHit] = []
        for cid, score in ranked:
            if cid not in by_id:  # chunk vừa bị xoá hoặc tài liệu đang xử lý
                continue
            c, title, fname = by_id[cid]
            hits.append(
                ChunkHit(
                    chunk_id=c.id,
                    text=c.text,
                    document_id=c.document_id,
                    document_title=title,
                    source=fname,
                    page=c.page,
                    start_page=c.start_page,
                    end_page=c.end_page,
                    section=c.section,
                    strategy=strategy,
                    ordinal=c.ordinal,
                    score=round(float(score), 6),
                    bm25_rank=bm25_rank.get(cid),
                    faiss_rank=faiss_rank.get(cid),
                )
            )
        return hits
