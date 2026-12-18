"""Embedding bằng SentenceTransformer (tải muộn, thread-safe)."""
from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from ..config import get_settings

QUERY_CACHE_SIZE = 256


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        # Họ model E5 yêu cầu tiền tố query:/passage:
        self._e5 = "e5" in model_name.lower()
        # Vector câu hỏi không phụ thuộc chiến lược chunking: chế độ so sánh fixed/recursive
        # (và hỏi lại cùng câu) không phải mã hoá lại.
        self._qcache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._qlock = threading.Lock()

        self._warm = False
        # mã hoá song song cùng một câu hỏi (chế độ so sánh gửi 2 request cùng lúc) chỉ chạy model một lần
        self._inflight: dict[str, threading.Lock] = {}

    @property
    def ready(self) -> bool:
        """Đã tải model VÀ đã chạy thử với câu dài như thật (truy vấn đầu không còn chậm ~10 s)."""
        return self._model is not None and self._warm

    def warmup(self) -> None:
        """Lần suy luận đầu với câu dài mới khởi tạo hết kernel của torch (đo được ~9 s trong Docker);
        chạy trước vài câu có độ dài khác nhau để người dùng đầu tiên không phải chờ."""
        try:
            samples = [
                "warmup",
                "Tham số efConstruction của HNSW có giá trị bao nhiêu và được đặt ở bước nào?",
                "Nếu ảnh đúng không nằm trong danh sách ứng viên ban đầu thì bước chấm lại có cứu được "
                "không, và hệ thống nên điều chỉnh CANDIDATE_K như thế nào để cân bằng recall và latency?",
            ]
            for _ in range(2):
                for s in samples:
                    self._encode([f"query: {s}" if self._e5 else s])
        finally:
            self._warm = True  # kể cả khi lỗi: không chặn giao diện mãi mãi

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer(self.model_name)
                    model.max_seq_length = min(getattr(model, "max_seq_length", 512) or 512, 512)
                    self._model = model
        return self._model

    @property
    def dim(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self._load().encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,  # cosine == inner product
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vecs, dtype="float32")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        if self._e5:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def clear_query_cache(self) -> None:
        with self._qlock:
            self._qcache.clear()

    def encode_query(self, query: str) -> np.ndarray:
        with self._qlock:
            hit = self._qcache.get(query)
            if hit is not None:
                self._qcache.move_to_end(query)
                return hit.copy()
            key_lock = self._inflight.setdefault(query, threading.Lock())
        with key_lock:  # request thứ hai cùng câu hỏi chờ request đầu rồi lấy cache
            with self._qlock:
                hit = self._qcache.get(query)
            if hit is None:
                hit = self._encode([f"query: {query}" if self._e5 else query])
                with self._qlock:
                    self._qcache[query] = hit
                    while len(self._qcache) > QUERY_CACHE_SIZE:
                        self._qcache.popitem(last=False)
        with self._qlock:
            if query in self._qcache:
                self._qcache.move_to_end(query)
            self._inflight.pop(query, None)
        return hit.copy()


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(get_settings().embedding_model)
    return _embedder
