"""Chiến lược chunking: fixed-size và recursive.

Cả hai trả về các span (start, end) trỏ vào *cùng một* chuỗi văn bản của tài liệu,
nhờ đó ta tính chính xác trang bắt đầu/kết thúc và section của từng chunk.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Callable

from .pdf_loader import PageText
from .sections import detect_headings, section_at

PAGE_JOINER = "\n\n"
MIN_CHUNK_CHARS = 30
SLIDE_MEDIAN_CHARS = 900  # trung vị ký tự/trang dưới ngưỡng này → coi là bộ slide


@dataclass
class Span:
    start: int
    end: int


@dataclass
class ChunkDraft:
    ordinal: int
    text: str
    page: int
    start_page: int
    end_page: int
    section: str | None
    char_len: int


# ---------------------------------------------------------------- corpus
@dataclass
class Corpus:
    text: str
    page_starts: list[int]  # offset bắt đầu của từng trang
    page_numbers: list[int]
    slide_headings: list[tuple[int, str]] = field(default_factory=list)  # chỉ có khi là bộ slide

    def page_at(self, offset: int) -> int:
        i = bisect.bisect_right(self.page_starts, max(offset, 0)) - 1
        return self.page_numbers[max(i, 0)]


def _slide_heading(text: str) -> str | None:
    """Slide: dòng 1 là nhóm (vd "PHA B"), dòng 2 là tiêu đề → "PHA B – Tiêu đề"."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return None
    if len(lines) > 1 and not lines[1].isdigit():
        return f"{lines[0]} – {lines[1]}"[:200]
    return lines[0][:200]


def _is_slide_deck(pages: list[PageText]) -> bool:
    lengths = sorted(len(p.text) for p in pages if p.text.strip())
    return len(lengths) >= 10 and lengths[len(lengths) // 2] < SLIDE_MEDIAN_CHARS


def build_corpus(pages: list[PageText]) -> Corpus:
    parts: list[str] = []
    starts: list[int] = []
    numbers: list[int] = []
    pos = 0
    for p in pages:
        if not p.text.strip():
            continue
        if parts:
            pos += len(PAGE_JOINER)
        starts.append(pos)
        numbers.append(p.page)
        parts.append(p.text)
        pos += len(p.text)
    corpus = Corpus(text=PAGE_JOINER.join(parts), page_starts=starts, page_numbers=numbers)
    if _is_slide_deck(pages):
        # Bộ slide không có chương/mục dạng văn bản: dùng tiêu đề từng slide làm section.
        for start, text in zip(starts, (p for p in pages if p.text.strip())):
            h = _slide_heading(text.text)
            if h:
                corpus.slide_headings.append((start, h))
    return corpus


# ------------------------------------------------------------ fixed size
def fixed_spans(text: str, size: int, overlap: int) -> list[Span]:
    """Cửa sổ trượt theo ký tự, lùi về ranh giới từ để không cắt giữa từ."""
    _validate(size, overlap)
    n = len(text)
    spans: list[Span] = []
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            window_floor = start + int(size * 0.8)
            cut = max(text.rfind(" ", window_floor, end), text.rfind("\n", window_floor, end))
            if cut > start:
                end = cut
        spans.append(Span(start, end))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        # tránh bắt đầu giữa từ
        while 0 < nxt < n and not text[nxt - 1].isspace():
            nxt += 1
            if nxt >= end:
                nxt = end
                break
        start = nxt
    return spans


# -------------------------------------------------------------- recursive
_SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]


def _split_atoms(text: str, base: int, seps: list[str], size: int) -> list[tuple[int, int]]:
    """Tách thành các "atom" liên tiếp, mỗi atom dài <= size; separator dính vào cuối atom."""
    if len(text) <= size:
        return [(base, base + len(text))] if text else []
    if not seps:
        return [(base + i, base + min(i + size, len(text))) for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts: list[tuple[int, int]] = []
    pos = 0
    while pos < len(text):
        idx = text.find(sep, pos)
        if idx == -1:
            parts.append((pos, len(text)))
            break
        parts.append((pos, idx + len(sep)))
        pos = idx + len(sep)
    if len(parts) <= 1:
        return _split_atoms(text, base, rest, size)
    out: list[tuple[int, int]] = []
    for s, e in parts:
        piece = text[s:e]
        if len(piece) <= size:
            out.append((base + s, base + e))
        else:
            out.extend(_split_atoms(piece, base + s, rest, size))
    return out


def recursive_spans(text: str, size: int, overlap: int) -> list[Span]:
    """Tách theo đoạn → dòng → câu → từ rồi gộp các atom tới `size`, giữ `overlap` ký tự."""
    _validate(size, overlap)
    atoms = _split_atoms(text, 0, _SEPARATORS, size)
    spans: list[Span] = []
    cur: list[tuple[int, int]] = []
    cur_len = 0
    for a in atoms:
        length = a[1] - a[0]
        if cur and cur_len + length > size:
            spans.append(Span(cur[0][0], cur[-1][1]))
            while cur and (cur_len > overlap or cur_len + length > size):
                removed = cur.pop(0)
                cur_len -= removed[1] - removed[0]
        cur.append(a)
        cur_len += length
    if cur:
        spans.append(Span(cur[0][0], cur[-1][1]))
    return spans


def _validate(size: int, overlap: int) -> None:
    if size < 100:
        raise ValueError("chunk_size phải >= 100")
    if not 0 <= overlap < size // 2:
        raise ValueError("chunk_overlap phải trong [0, chunk_size/2)")


SPAN_FUNCS: dict[str, Callable[[str, int, int], list[Span]]] = {
    "fixed": fixed_spans,
    "recursive": recursive_spans,
}


def available_strategies() -> list[str]:
    return list(SPAN_FUNCS)


# ------------------------------------------------------------------ main
def chunk_corpus(corpus: Corpus, strategy: str, size: int, overlap: int) -> list[ChunkDraft]:
    if strategy not in SPAN_FUNCS:
        raise ValueError(f"Chiến lược chunking không hỗ trợ: {strategy}")
    text = corpus.text
    headings = corpus.slide_headings or detect_headings(text)
    drafts: list[ChunkDraft] = []
    for span in SPAN_FUNCS[strategy](text, size, overlap):
        raw = text[span.start : span.end]
        piece = raw.strip()
        if not piece:
            continue
        lead = len(raw) - len(raw.lstrip())
        start = span.start + lead
        end = start + len(piece)
        if len(piece) < MIN_CHUNK_CHARS and drafts:
            continue  # bỏ mảnh vụn; nội dung đã nằm trong overlap của chunk trước
        drafts.append(
            ChunkDraft(
                ordinal=len(drafts),
                text=piece,
                page=corpus.page_at(start),
                start_page=corpus.page_at(start),
                end_page=corpus.page_at(end - 1),
                section=section_at(headings, start),
                char_len=len(piece),
            )
        )
    return drafts


def chunk_pages(pages: list[PageText], strategy: str, size: int, overlap: int) -> list[ChunkDraft]:
    return chunk_corpus(build_corpus(pages), strategy, size, overlap)
