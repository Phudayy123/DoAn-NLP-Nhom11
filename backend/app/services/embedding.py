"""Embedding bằng SentenceTransformer (tải muộn, thread-safe)."""
from __future__ import annotations

import threading

import numpy as np

from ..config import get_settings


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        # Họ model E5 yêu cầu tiền tố query:/passage:
        self._e5 = "e5" in model_name.lower()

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

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([f"query: {query}" if self._e5 else query])


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(get_settings().embedding_model)
    return _embedder
