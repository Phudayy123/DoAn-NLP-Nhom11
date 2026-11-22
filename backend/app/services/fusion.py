"""Hàm thuần (không phụ thuộc DB/model) cho hợp nhất kết quả và ước lượng token."""
from __future__ import annotations


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank_i(d)), rank bắt đầu từ 1.

    Khi bằng điểm, giữ thứ tự xuất hiện đầu tiên để kết quả ổn định.
    """
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    order = 0
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in first_seen:
                first_seen[cid] = order
                order += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def estimate_tokens(text: str) -> int:
    """Ước lượng thô (~3.5 ký tự/token); đủ để so sánh các cấu hình với nhau."""
    return max(1, round(len(text) / 3.5)) if text else 0
