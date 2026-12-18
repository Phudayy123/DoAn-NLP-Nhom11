"""Kiểm định thống kê ghép cặp theo từng câu hỏi cho các so sánh chính.

Chạy (từ thư mục backend, sau khi đã có các file kết quả trong eval/ket_qua):
    python -m eval.stats

Với mỗi so sánh B so với A (cùng câu hỏi, cùng chiến lược chunking):
 - mean_diff: chênh lệch trung bình của chỉ số (B − A)
 - win/loss/tie: số câu B tốt hơn / kém hơn / bằng A
 - p_sign: sign test chính xác hai phía trên các câu khác nhau (bỏ câu hoà)
 - ci95: khoảng tin cậy 95% của mean_diff bằng bootstrap theo câu (10 000 lần, seed 0)
Cỡ mẫu nhỏ (8–32 câu) nên p < 0.05 rất khó đạt; khoảng tin cậy chứa 0 nghĩa là chưa đủ bằng chứng.
"""
from __future__ import annotations

import csv
import random
from math import comb
from pathlib import Path

D = Path("eval/ket_qua")
METRICS = ["hit", "mrr"]


def load(path: str, mode: str | None = None, method: str | None = None) -> dict[tuple[str, str], dict]:
    with open(D / path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if mode and r.get("mode") != mode:
            continue
        if method and r.get("method") != method:
            continue
        out[(r["id"], r["strategy"])] = r
    return out


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def bootstrap_ci(diffs: list[float], reps: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def compare(name: str, a: dict, b: dict, strategy: str) -> list[dict]:
    keys = sorted(k for k in a if k in b and k[1] == strategy)
    rows = []
    for m in METRICS:
        diffs = [float(b[k][m]) - float(a[k][m]) for k in keys]
        w = sum(d > 1e-9 for d in diffs)
        l_ = sum(d < -1e-9 for d in diffs)
        lo, hi = bootstrap_ci(diffs)
        rows.append({
            "so_sanh": name, "strategy": strategy, "metric": m, "n": len(keys),
            "A": round(sum(float(a[k][m]) for k in keys) / len(keys), 3),
            "B": round(sum(float(b[k][m]) for k in keys) / len(keys), 3),
            "mean_diff": round(sum(diffs) / len(diffs), 3),
            "win": w, "loss": l_, "tie": len(diffs) - w - l_,
            "p_sign": round(sign_test(w, l_), 3),
            "ci95": f"[{lo:+.3f}, {hi:+.3f}]",
        })
    return rows


def merged(*dicts: dict) -> dict:
    out = {}
    for d in dicts:
        out.update(d)
    return out


def main() -> int:
    comps = []
    # 1. Giảm điểm trang bìa: bộ 22 câu, bộ kiểm tra riêng 10 câu, và gộp 32 câu (Hybrid)
    old22, new22 = load("results_bgem3.csv", "hybrid"), load("results_bgem3_cover.csv", "hybrid")
    old10, new10 = load("results_heldout_cover1.0.csv", "hybrid"), load("results_heldout_cover0.5.csv", "hybrid")
    comps.append(("Bìa 0.5 vs tắt — 22 câu (Hybrid)", old22, new22))
    comps.append(("Bìa 0.5 vs tắt — kiểm tra riêng 10 câu (Hybrid)", old10, new10))
    comps.append(("Bìa 0.5 vs tắt — gộp 32 câu (Hybrid)", merged(old22, old10), merged(new22, new10)))
    # 2. Hybrid so với từng nhánh (22 câu, cấu hình mặc định: tắt giảm điểm bìa = results_bgem3.csv)
    comps.append(("Hybrid vs BM25 — 22 câu", load("results_bgem3.csv", "bm25"), old22))
    comps.append(("Hybrid vs Semantic — 22 câu", load("results_bgem3.csv", "semantic"), old22))
    # 3. Viết lại câu hỏi (22 câu, Hybrid, cấu hình mặc định)
    comps.append(("Viết lại câu hỏi vs không — 22 câu (Hybrid)", old22, load("results_bgem3_rewrite.csv", "hybrid")))
    # 4. Hỏi tiếp (8 cặp, Hybrid)
    f_none = load("results_followup.csv", method="none")
    f_concat = load("results_followup.csv", method="concat")
    f_llm = load("results_followup.csv", method="llm")
    comps.append(("Hỏi tiếp: ghép câu vs không lịch sử — 8 cặp", f_none, f_concat))
    comps.append(("Hỏi tiếp: LLM viết lại vs không lịch sử — 8 cặp", f_none, f_llm))
    comps.append(("Hỏi tiếp: LLM viết lại vs ghép câu — 8 cặp", f_concat, f_llm))

    rows = []
    for name, a, b in comps:
        for strategy in ("fixed", "recursive"):
            rows.extend(compare(name, a, b, strategy))

    with open(D / "stats.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    cur = None
    for r in rows:
        if r["so_sanh"] != cur:
            cur = r["so_sanh"]
            print(f"\n{cur}")
        print(f"  {r['strategy']:<9} {r['metric']:<4} n={r['n']:<3} A={r['A']:.3f} B={r['B']:.3f} "
              f"Δ={r['mean_diff']:+.3f}  thắng/thua/hoà={r['win']}/{r['loss']}/{r['tie']}  "
              f"p={r['p_sign']:.3f}  CI95={r['ci95']}")
    print(f"\nĐã ghi {D / 'stats.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
