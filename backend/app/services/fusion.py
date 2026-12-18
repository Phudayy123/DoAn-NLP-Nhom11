"""Hàm thuần (không phụ thuộc DB/model) cho hợp nhất kết quả và ước lượng token."""
from __future__ import annotations


def rrf_fuse(
    rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = Σ w_i / (k + rank_i(d)), rank bắt đầu từ 1.

    weights mặc định toàn 1 (RRF gốc). Khi bằng điểm, giữ thứ tự xuất hiện đầu tiên để kết quả ổn định.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("số trọng số phải bằng số danh sách xếp hạng")
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    order = 0
    for ranking, w in zip(rankings, weights):
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            if cid not in first_seen:
                first_seen[cid] = order
                order += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def page_overlap(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """Mức trùng trang giữa hai chunk (document_id, start_page, end_page):
    số trang chung / số trang của chunk ngắn hơn. Khác tài liệu → 0."""
    if a[0] != b[0]:
        return 0.0
    common = min(a[2], b[2]) - max(a[1], b[1]) + 1
    if common <= 0:
        return 0.0
    shorter = min(a[2] - a[1], b[2] - b[1]) + 1
    return common / shorter


def select_diverse(spans: list[tuple[int, int, int]], k: int, threshold: float) -> list[int]:
    """Chọn tối đa k vị trí theo thứ tự đã xếp hạng, bỏ chunk trùng trang >= threshold với chunk
    đã chọn (threshold <= 0 hoặc > 1 = tắt). Nếu bỏ trùng làm thiếu, bù lại bằng các chunk bị bỏ."""
    if threshold <= 0 or threshold > 1:
        return list(range(min(k, len(spans))))
    chosen: list[int] = []
    skipped: list[int] = []
    for i, sp in enumerate(spans):
        if len(chosen) >= k:
            break
        if any(page_overlap(sp, spans[j]) >= threshold for j in chosen):
            skipped.append(i)
        else:
            chosen.append(i)
    chosen.extend(skipped[: k - len(chosen)])
    return sorted(chosen)


def estimate_tokens(text: str) -> int:
    """Ước lượng thô (~3.5 ký tự/token); đủ để so sánh các cấu hình với nhau."""
    return max(1, round(len(text) / 3.5)) if text else 0
