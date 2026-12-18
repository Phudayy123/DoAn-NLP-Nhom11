"""Chỉ số retrieval thuần Python (không phụ thuộc DB/model) — dùng được cả trong test.

Đơn vị đáp án (ground truth unit) có dạng (source, kind, value):
  - ("buoi_7", "p", "41")          trang 41 của tài liệu có tên chứa "buoi_7"
  - ("", "s", "gradient descent")  section chứa chuỗi này (mọi tài liệu)
Trong CSV, cột gt_pages là danh sách ngăn cách bởi ';'. Mỗi phần tử là "27" (dùng gt_source)
hoặc "Buoi_7:41" (chỉ định tài liệu riêng — dùng cho câu hỏi tổng hợp nhiều tài liệu).
"""
from __future__ import annotations

import math
import re

Unit = tuple[str, str, str]


def parse_units(row: dict) -> list[Unit]:
    default_src = (row.get("gt_source") or "").strip().lower()
    units: list[Unit] = []
    for item in (row.get("gt_pages") or "").split(";"):
        item = item.strip()
        if not item:
            continue
        src, _, page = item.rpartition(":")
        units.append(((src.strip().lower() or default_src), "p", str(int(page))))
    if units:
        return units
    sec = (row.get("gt_section") or "").strip().lower()
    return [(default_src, "s", sec)] if sec else []


def _src_match(src: str, name: str) -> bool:
    """Khớp tên tài liệu theo ranh giới số: "buoi_1" khớp "Slide_Buoi_1_x.pdf" nhưng KHÔNG khớp "Buoi_10"."""
    return re.search(re.escape(src) + r"(?!\d)", name.lower()) is not None


def hit_matches(hit, unit: Unit) -> bool:
    """`hit` cần có: source, document_title, start_page, end_page, section."""
    src, kind, val = unit
    if src and not (_src_match(src, hit.source) or _src_match(src, hit.document_title)):
        return False
    if kind == "p":
        return hit.start_page <= int(val) <= hit.end_page
    return bool(val) and val in (hit.section or "").lower()


def score_query(hits: list, units: list[Unit], k: int) -> dict[str, float]:
    hits = hits[:k]
    rel = [any(hit_matches(h, u) for u in units) for h in hits]
    covered = sum(any(hit_matches(h, u) for h in hits) for u in units)
    first = next((i for i, r in enumerate(rel, start=1) if r), None)
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(rel, start=1) if r)
    # lý tưởng: mọi đáp án (hoặc mọi chunk trúng, nếu nhiều hơn) nằm ở đầu danh sách => nDCG <= 1
    n_ideal = min(k, max(len(units), sum(rel)))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, n_ideal + 1))
    return {
        "precision": sum(rel) / k,
        "recall": covered / len(units) if units else 0.0,
        "hit": 1.0 if any(rel) else 0.0,
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }
