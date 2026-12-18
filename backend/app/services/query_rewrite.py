"""Chuẩn bị truy vấn trước khi truy xuất: hỏi tiếp theo lịch sử + mở rộng từ khoá cho BM25.

Một lần gọi LLM trả về hai thứ:
 - CÂU HỎI: câu hỏi tự đủ nghĩa (thay "nó", "cái đó"… bằng đối tượng trong lịch sử hội thoại);
 - TỪ KHÓA: thuật ngữ/từ đồng nghĩa (kể cả tiếng Anh) mà tài liệu có thể dùng.

Cách dùng kết quả:
 - BM25 nhận câu hỏi tự đủ nghĩa + từ khoá (khi bật viết lại) → khắc phục lệch từ vựng kiểu câu S02
   ("danh sách ứng viên", "chấm lại" ↔ "candidate pool", "reranker").
 - FAISS nhận câu hỏi tự đủ nghĩa khi có lịch sử; không có lịch sử thì giữ nguyên câu gốc
   (embedding đã xử lý tốt diễn đạt lại, thêm từ khoá chỉ gây nhiễu).
Không có LLM hoặc LLM lỗi → fallback: dùng câu gốc (có lịch sử thì ghép thêm câu hỏi trước).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from ..config import Settings
from .llm import AnswerGenerator, format_history

log = logging.getLogger(__name__)

REWRITE_PROMPT = """Bạn chuẩn bị truy vấn tìm kiếm cho hệ thống hỏi đáp trên tài liệu học tập (tiếng Việt, xen nhiều thuật ngữ tiếng Anh).
Nhiệm vụ: KHÔNG trả lời câu hỏi. Chỉ trả về đúng hai dòng theo mẫu:
CÂU HỎI: <câu hỏi tự đủ nghĩa>
TỪ KHÓA: <4–10 từ khoá, cách nhau bởi dấu phẩy>

Quy tắc:
1. Nếu có LỊCH SỬ và câu hỏi mới dùng đại từ hoặc nói tắt ("nó", "cái đó", "bước này", "còn … thì sao"), thay bằng đối tượng cụ thể trong lịch sử. Nếu câu hỏi đã tự đủ nghĩa, giữ nguyên.
2. TỪ KHÓA gồm thuật ngữ chuyên ngành và cách gọi tương đương mà tài liệu có thể dùng, nhất là thuật ngữ tiếng Anh (ví dụ "chấm lại" → reranking, reranker; "danh sách ứng viên" → candidate pool, top-M).
3. Không thêm thông tin, con số hay kết luận không có trong câu hỏi. Không giải thích."""

# chấp nhận cả dạng markdown "**Câu hỏi:** …" lẫn "**Câu hỏi**: …"
_LINE_Q = re.compile(r"^\s*\**\s*C[ÂA]U H[ỎO]I\s*\**\s*:\s*\**\s*(.+)$", re.I | re.M)
_LINE_K = re.compile(r"^\s*\**\s*T[ỪU] KH[ÓO]A\s*\**\s*:\s*\**\s*(.+)$", re.I | re.M)


@dataclass
class QueryPlan:
    bm25_query: str
    semantic_query: str
    rewritten: str | None = None  # câu hỏi tự đủ nghĩa do LLM viết (None nếu không viết lại)
    keywords: str | None = None
    rewrite_ms: float = 0.0
    source: str = "none"  # none | llm | cache | fallback


def parse_rewrite(text: str) -> tuple[str | None, str | None]:
    """Tách (câu hỏi, từ khoá) từ đầu ra LLM; thiếu dòng nào thì trả None cho dòng đó."""
    q = _LINE_Q.search(text or "")
    k = _LINE_K.search(text or "")
    question = q.group(1).strip().strip('"“”') if q else None
    keywords = k.group(1).strip().strip(".") if k else None
    return (question or None), (keywords or None)


class QueryRewriter:
    def __init__(self, settings: Settings, generator: AnswerGenerator):
        self.s = settings
        self.gen = generator
        self._cache: OrderedDict[str, tuple[str | None, str | None]] = OrderedDict()
        # Khoá theo từng câu hỏi (không khoá chung): chế độ so sánh gửi 2 request cùng câu hỏi →
        # request sau chờ request trước rồi dùng cache (một lần gọi LLM); người khác hỏi câu khác
        # không phải chờ khi LLM chậm.
        self._lock = threading.Lock()  # chỉ bảo vệ _cache và _inflight, không giữ khi gọi LLM
        self._inflight: dict[str, threading.Lock] = {}

    @staticmethod
    def cache_key(query: str, history: list) -> str:
        return json.dumps(
            [query.strip(), [[t.question.strip(), (t.answer or "").strip()[:600]] for t in history]],
            ensure_ascii=False,
        )

    def load_cache(self, data: dict[str, list]) -> None:
        for k, v in data.items():
            self._cache[k] = (v[0], v[1])

    def dump_cache(self) -> dict[str, list]:
        return {k: list(v) for k, v in self._cache.items()}

    def _llm_rewrite(self, query: str, history: list) -> tuple[str | None, str | None]:
        user = ""
        if history:
            user += f"LỊCH SỬ:\n{format_history(history, 300)}\n\n"
        user += f"CÂU HỎI MỚI: {query}"
        text = self.gen.complete(
            REWRITE_PROMPT, user, self.s.rewrite_timeout_s, max_tokens=512, temperature=0.0
        )
        return parse_rewrite(text)

    def plan(self, query: str, history: list | None = None, rewrite: bool | None = None) -> QueryPlan:
        history = list(history or [])[-self.s.history_turns :] if self.s.history_turns > 0 else []
        use_rewrite = self.s.query_rewrite if rewrite is None else rewrite
        if not history and not use_rewrite:
            return QueryPlan(bm25_query=query, semantic_query=query)

        t0 = time.perf_counter()
        key = self.cache_key(query, history)
        source = "cache"
        question = keywords = None
        with self._lock:
            key_lock = self._inflight.setdefault(key, threading.Lock())
        with key_lock:
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
            if cached is not None:
                question, keywords = cached
            elif self.gen.enabled:
                try:
                    question, keywords = self._llm_rewrite(query, history)
                    source = "llm"
                    if question or keywords:
                        with self._lock:
                            self._cache[key] = (question, keywords)
                            while len(self._cache) > 512:
                                self._cache.popitem(last=False)
                except Exception:  # noqa: BLE001 — viết lại thất bại không được làm hỏng truy vấn
                    log.exception("Viết lại câu hỏi thất bại, dùng câu gốc")
        with self._lock:
            self._inflight.pop(key, None)
        ms = round((time.perf_counter() - t0) * 1000, 2)

        if not question and not keywords:
            # Không có LLM / LLM lỗi: hỏi tiếp thì ghép câu hỏi trước để vẫn có ngữ cảnh
            prev = history[-1].question.strip() if history else ""
            q = f"{prev} {query}".strip()
            return QueryPlan(bm25_query=q, semantic_query=q, rewrite_ms=ms, source="fallback" if history else "none")

        # Không có lịch sử thì câu hỏi vốn đã tự đủ nghĩa: giữ nguyên câu gốc (LLM hay diễn đạt lại
        # dù được dặn giữ nguyên, làm truy vấn trôi nghĩa), chỉ lấy phần từ khoá.
        standalone = (question or query) if history else query
        bm25 = standalone
        if use_rewrite and keywords:
            bm25 = f"{standalone} {keywords.replace(',', ' ')}"
        semantic = standalone if history else query
        return QueryPlan(
            bm25_query=bm25,
            semantic_query=semantic,
            rewritten=standalone if standalone.strip() != query.strip() else None,
            keywords=keywords if use_rewrite else None,
            rewrite_ms=ms,
            source=source,
        )
