"""Phát hiện heading (chương/mục/điều) bằng heuristic để gán metadata `section`."""
from __future__ import annotations

import bisect
import re

_HEADING_PATTERNS = [
    # Chương 3: ..., CHƯƠNG III, Chapter 2 ..., Section 3.2 ..., Phần 1 ...
    re.compile(r"^(chương|chapter|section|phần|part|bài|lecture)\s+[\dIVXivx]+([.:)\-–]|\s|$).{0,120}$", re.I),
    # Điều 12. ..., Mục II. ...
    re.compile(r"^(điều|mục)\s+[\dIVXivx]+([.:)\-–]|\s|$).{0,160}$", re.I),
    # 3.2 Gradient Descent / 1. Giới thiệu / 2.1.3 Tiêu đề
    re.compile(r"^\d+(\.\d+){0,3}\.?\s+[A-ZÀ-ỴĐ0-9][^\n]{2,100}[^.\n]$"),
]

_LINE_RE = re.compile(r"^.*$", re.M)


def is_heading(line: str) -> bool:
    line = line.strip()
    if not (3 <= len(line) <= 140):
        return False
    return any(p.match(line) for p in _HEADING_PATTERNS)


def detect_headings(text: str) -> list[tuple[int, str]]:
    """Trả về [(offset, heading)] theo thứ tự xuất hiện."""
    out: list[tuple[int, str]] = []
    for m in _LINE_RE.finditer(text):
        line = m.group(0).strip()
        if line and is_heading(line):
            out.append((m.start(), line[:300]))
    return out


def section_at(headings: list[tuple[int, str]], offset: int) -> str | None:
    """Heading gần nhất nằm ở hoặc trước `offset`."""
    if not headings:
        return None
    offsets = [h[0] for h in headings]
    i = bisect.bisect_right(offsets, offset) - 1
    return headings[i][1] if i >= 0 else None
