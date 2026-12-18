"""Xếp hạng lại (rerank) bằng cross-encoder: chấm điểm trực tiếp từng cặp (câu hỏi, đoạn).

Bi-encoder (FAISS) và BM25 lấy nhanh một tập ứng viên rộng; cross-encoder đọc câu hỏi và
đoạn văn *cùng lúc* nên đánh giá mức liên quan chính xác hơn, nhưng chậm nên chỉ áp dụng
cho vài chục ứng viên. Tải model muộn và thread-safe như Embedder.
"""
from __future__ import annotations

import threading

from ..config import get_settings


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.model_name)

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name, max_length=512)
        return self._model

    def warmup(self) -> None:
        if self.enabled:
            self._load()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self._load().predict(
            [(query, t) for t in texts], batch_size=32, show_progress_bar=False
        )
        return [float(s) for s in scores]


_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker(get_settings().reranker_model)
    return _reranker
