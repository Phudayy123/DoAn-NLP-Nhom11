"""Kho index: FAISS (semantic) + BM25 (keyword) cho từng chiến lược chunking.

Nguồn sự thật là bảng `chunks`. Index luôn dựng lại được từ DB.
FAISS dùng IndexIDMap nên vector được định danh bằng đúng `chunk_id` của DB,
BM25 cũng dùng cùng chunk_id => RRF hợp nhất chính xác theo cùng một nội dung.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings
from ..models import Chunk
from .bm25 import BM25Index
from .embedding import Embedder

log = logging.getLogger(__name__)


@dataclass
class StrategyIndex:
    faiss: object  # faiss.IndexIDMap
    bm25: BM25Index
    chunk_doc: dict[int, int] = field(default_factory=dict)  # chunk_id -> document_id


class IndexStore:
    def __init__(self, settings: Settings, embedder: Embedder):
        self.settings = settings
        self.embedder = embedder
        self.lock = threading.RLock()
        self._indexes: dict[str, StrategyIndex] = {}

    # ------------------------------------------------------------ paths
    def _path(self, strategy: str) -> Path:
        d = self.settings.index_dir / strategy
        d.mkdir(parents=True, exist_ok=True)
        return d / "faiss.index"

    def _new_faiss(self):
        import faiss

        return faiss.IndexIDMap(faiss.IndexFlatIP(self.embedder.dim))


    def _save(self, strategy: str) -> None:
        import faiss

        path = self._path(strategy)
        tmp = path.with_suffix(".tmp")
        index = self._indexes[strategy].faiss
        faiss.write_index(index, str(tmp))
        os.replace(tmp, path)
        meta_path = path.with_name("meta.json")
        meta_tmp = meta_path.with_suffix(".tmp")
        # ghi model đã tạo vector để lần sau phát hiện được khi đổi EMBEDDING_MODEL
        meta = {"embedding_model": self.embedder.model_name, "dim": int(index.d)}
        meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(meta_tmp, meta_path)

    def _stale_reason(self, path: Path, index, rows) -> str | None:
        """Lý do phải dựng lại index đã lưu (None = dùng được)."""
        meta_path = path.with_name("meta.json")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "thiếu meta.json (không rõ model đã tạo vector)"
        if meta.get("embedding_model") != self.embedder.model_name:
            return f"đổi model {meta.get('embedding_model')} → {self.embedder.model_name}"
        if index.d != meta.get("dim"):  # không gọi embedder.dim để khỏi tải model lúc khởi động
            return f"số chiều {index.d} khác meta ({meta.get('dim')})"
        if index.ntotal != len(rows):
            return f"lệch DB ({index.ntotal} vector vs {len(rows)} chunk)"
        import faiss

        if set(faiss.vector_to_array(index.id_map).tolist()) != {r.id for r in rows}:
            return "chunk_id trong FAISS khác DB"
        return None

    # ------------------------------------------------------------- load
    def load_all(self, db: Session) -> None:
        """Gọi lúc khởi động. Nếu thiếu file FAISS mà DB có chunk thì embed lại."""
        for strategy in self.settings.strategies:
            self._load_strategy(db, strategy)

    def _load_strategy(self, db: Session, strategy: str) -> None:
        import faiss

        rows = db.execute(
            select(Chunk.id, Chunk.document_id, Chunk.text).where(Chunk.strategy == strategy)
        ).all()
        path = self._path(strategy)
        if path.exists():
            index = faiss.read_index(str(path))
            reason = self._stale_reason(path, index, rows) if (rows or index.ntotal) else None
            if reason:
                log.warning("FAISS(%s): %s → embed lại %s chunk", strategy, reason, len(rows))
                index = self._embed_all(rows)
        elif rows:
            log.info("Không thấy FAISS(%s), embed lại %s chunk", strategy, len(rows))
            index = self._embed_all(rows)
        else:
            index = None  # tạo muộn để không phải tải model khi chưa có dữ liệu

        with self.lock:
            self._indexes[strategy] = StrategyIndex(
                faiss=index,
                bm25=BM25Index([r.id for r in rows], [r.text for r in rows]),
                chunk_doc={r.id: r.document_id for r in rows},
            )
            if index is not None:
                self._save(strategy)

    def _embed_all(self, rows):
        index = self._new_faiss()
        if rows:
            vecs = self.embedder.encode_passages([r.text for r in rows])
            index.add_with_ids(vecs, np.asarray([r.id for r in rows], dtype="int64"))
        return index

    # --------------------------------------------------------- mutate
    def add_chunks(self, db: Session, strategy: str, rows: list[tuple[int, int, str]], vecs: np.ndarray) -> None:
        """rows = [(chunk_id, document_id, text)], vecs đã normalize. Gọi sau khi commit chunks."""
        with self.lock:
            idx = self._indexes.setdefault(
                strategy, StrategyIndex(faiss=None, bm25=BM25Index([], []), chunk_doc={})
            )
            if idx.faiss is None:
                idx.faiss = self._new_faiss()
            idx.faiss.add_with_ids(vecs, np.asarray([r[0] for r in rows], dtype="int64"))
            self._save(strategy)
        self.refresh_bm25(db, strategy)

    def remove_chunks(self, db: Session, strategy: str, chunk_ids: list[int]) -> None:
        if not chunk_ids:
            return
        with self.lock:
            idx = self._indexes.get(strategy)
            if idx and idx.faiss is not None:
                idx.faiss.remove_ids(np.asarray(chunk_ids, dtype="int64"))
                self._save(strategy)
        self.refresh_bm25(db, strategy)

    def refresh_bm25(self, db: Session, strategy: str) -> None:
        rows = db.execute(
            select(Chunk.id, Chunk.document_id, Chunk.text).where(Chunk.strategy == strategy)
        ).all()
        bm25 = BM25Index([r.id for r in rows], [r.text for r in rows])
        chunk_doc = {r.id: r.document_id for r in rows}
        with self.lock:
            idx = self._indexes.get(strategy)
            if idx is None:
                self._indexes[strategy] = StrategyIndex(faiss=None, bm25=bm25, chunk_doc=chunk_doc)
            else:
                idx.bm25, idx.chunk_doc = bm25, chunk_doc

    # ---------------------------------------------------------- query
    def get(self, strategy: str) -> StrategyIndex | None:
        return self._indexes.get(strategy)

    def search_bm25(self, strategy: str, query: str, n: int, doc_ids: set[int] | None):
        with self.lock:
            idx = self._indexes.get(strategy)
            if not idx:
                return []
            allowed = None
            if doc_ids is not None:
                allowed = {c for c, d in idx.chunk_doc.items() if d in doc_ids}
            return idx.bm25.search(query, n, allowed)

    def search_faiss(
        self, strategy: str, qvec: np.ndarray, n: int, doc_ids: set[int] | None
    ) -> list[tuple[int, float]]:
        with self.lock:
            idx = self._indexes.get(strategy)
            if not idx or idx.faiss is None or idx.faiss.ntotal == 0:
                return []
            k = idx.faiss.ntotal if doc_ids is not None else min(n, idx.faiss.ntotal)
            scores, ids = idx.faiss.search(qvec, k)
            out: list[tuple[int, float]] = []
            for cid, score in zip(ids[0], scores[0]):
                if cid == -1:
                    continue
                if doc_ids is not None and idx.chunk_doc.get(int(cid)) not in doc_ids:
                    continue
                out.append((int(cid), float(score)))
                if len(out) >= n:
                    break
            return out

    def status(self) -> dict[str, dict]:
        with self.lock:
            return {
                s: {
                    "bm25_chunks": len(i.bm25),
                    "faiss_vectors": int(i.faiss.ntotal) if i.faiss is not None else 0,
                }
                for s, i in self._indexes.items()
            }
