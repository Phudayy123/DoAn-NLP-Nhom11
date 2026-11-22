"""BM25 Okapi tự cài đặt (không phụ thuộc thư viện ngoài), dùng chung chunk_id với FAISS."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .nlp import Tokenizer, TokenizerConfig, get_default_tokenizer, make_tokenizer

# Tokenizer cơ sở (chỉ lowercase + tách theo \w+, giữ dấu tiếng Việt) — dùng làm baseline và trong test.
tokenize = make_tokenizer(TokenizerConfig())


class BM25Index:
    def __init__(
        self,
        ids: list[int],
        texts: list[str],
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Tokenizer | None = None,
    ):
        self.k1, self.b = k1, b
        self.tok = tokenizer or get_default_tokenizer()
        self.ids = list(ids)
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, text in enumerate(texts):
            tokens = self.tok(text)
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((idx, tf))
        n = len(self.ids)
        self.avgdl = (sum(self.doc_len) / n) if n else 0.0
        self.idf = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for term, p in self.postings.items()
        }

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, n: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        """Trả về [(chunk_id, score)] giảm dần; chỉ các chunk có score > 0."""
        if not self.ids:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in set(self.tok(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[idx] / (self.avgdl or 1.0))
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        out: list[tuple[int, float]] = []
        for idx, score in ranked:
            cid = self.ids[idx]
            if allowed is not None and cid not in allowed:
                continue
            out.append((cid, score))
            if len(out) >= n:
                break
        return out
