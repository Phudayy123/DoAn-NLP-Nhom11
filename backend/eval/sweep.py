"""Quét các tham số xếp hạng của Hybrid trên cùng index (không cần index lại).

Chạy (từ thư mục backend):
    python -m eval.sweep --questions eval/questions.csv --out eval/ket_qua/sweep_bgem3.csv

Tham số quét:
 - candidates_n  : số ứng viên mỗi nhánh (BM25, FAISS) trước RRF
 - rrf_w_bm25    : trọng số nhánh BM25 trong RRF (nhánh semantic giữ 1.0)
 - cover_penalty : hệ số nhân điểm chunk đầu tài liệu (trang bìa); 1 = tắt
 - dedup_overlap : ngưỡng trùng trang để bỏ chunk lặp trong Top-K; 0 = tắt
Model embedding chỉ tải một lần; vector câu hỏi được cache nên mỗi câu chỉ mã hoá một lần.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import statistics
import sys
from pathlib import Path

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.services.embedding import get_embedder
from app.services.index_store import IndexStore
from app.services.nlp import TokenizerConfig, set_default_config
from app.services.retrieval import Retriever
from app.state import state
from eval.metrics import parse_units, score_query

METRICS = ["precision", "recall", "hit", "mrr", "ndcg"]


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.csv")
    ap.add_argument("--out", default="eval/ket_qua/sweep_bgem3.csv")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--strategies", default=",".join(get_settings().strategies))
    ap.add_argument("--candidates", default="8,12,20")
    ap.add_argument("--w-bm25", default="1.0,0.8,0.6,0.5")
    ap.add_argument("--cover", default="1.0,0.5")
    ap.add_argument("--dedup", default="0,0.5")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    base = get_settings()
    set_default_config(TokenizerConfig.parse(base.bm25_tokenizer))
    init_db()
    embedder = get_embedder()
    state.store = IndexStore(base, embedder)
    retriever = Retriever(base, state.store, embedder)

    with open(args.questions, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not (r.get("id") or "").startswith("#") and r.get("query")]

    grid = list(
        itertools.product(
            [int(x) for x in _floats(args.candidates)],
            _floats(args.w_bm25),
            _floats(args.cover),
            _floats(args.dedup),
        )
    )
    out: list[dict] = []
    with SessionLocal() as db:
        state.store.load_all(db)
        embedder.encode_query("warmup")
        for n, w, cover, dedup in grid:
            retriever.s = dataclasses.replace(
                base, candidates_n=n, rrf_w_bm25=w, rrf_w_semantic=1.0, cover_penalty=cover, dedup_overlap=dedup
            )
            for strategy in args.strategies.split(","):
                per_q = []
                for r in rows:
                    res = retriever.search(db, r["query"], strategy, args.mode, args.top_k)
                    per_q.append((r, score_query(res.hits, parse_units(r), args.top_k)))
                row = {
                    "strategy": strategy,
                    "candidates_n": n,
                    "w_bm25": w,
                    "cover_penalty": cover,
                    "dedup_overlap": dedup,
                    **{m: round(statistics.mean(x[1][m] for x in per_q), 4) for m in METRICS},
                    # các câu trượt (Hit@k = 0) để đối chiếu từng câu
                    "missed": ";".join(r["id"] for r, m in per_q if m["hit"] == 0),
                }
                out.append(row)
                print(
                    f"{strategy:<10} n={n:<3} w_bm25={w:<4} cover={cover:<4} dedup={dedup:<4}  "
                    + "  ".join(f"{m[:4]}={row[m]:.3f}" for m in METRICS)
                    + f"  trượt: {row['missed'] or '—'}"
                )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nĐã ghi {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
