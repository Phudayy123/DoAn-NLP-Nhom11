"""Đánh giá truy xuất cho câu hỏi tiếp (follow-up) trong hội thoại.

Chạy (từ thư mục backend, cần GEMINI_API_KEY hoặc ANTHROPIC_API_KEY cho cách "llm"):
    python -m eval.run_followup --questions eval/followups.csv

Cột CSV: id, history (câu hỏi trước), query (câu hỏi tiếp, dùng đại từ/nói tắt), gt_source, gt_pages.
So sánh ba cách tạo truy vấn, cùng Hybrid Top-K:
 - none   : chỉ dùng câu hỏi tiếp (hệ thống không nhớ lịch sử)
 - concat : ghép câu hỏi trước + câu hỏi tiếp (fallback khi không có LLM)
 - llm    : LLM viết câu hỏi tiếp thành câu tự đủ nghĩa (không thêm từ khoá), như trong ứng dụng
Lịch sử chỉ gồm câu hỏi trước (không kèm câu trả lời) để kết quả tái lập được;
câu viết lại được cache vào --rewrite-cache.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.schemas import ChatTurn
from app.services.embedding import get_embedder
from app.services.index_store import IndexStore
from app.services.llm import AnswerGenerator
from app.services.nlp import TokenizerConfig, set_default_config
from app.services.query_rewrite import QueryRewriter
from app.services.retrieval import Retriever
from app.state import state
from eval.metrics import parse_units, score_query

METHODS = ["none", "concat", "llm"]
METRICS = ["precision", "recall", "hit", "mrr", "ndcg"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/followups.csv")
    ap.add_argument("--out", default="eval/ket_qua/results_followup.csv")
    ap.add_argument("--summary", default="eval/ket_qua/summary_followup.csv")
    ap.add_argument("--rewrite-cache", default="eval/ket_qua/followup_rewrite_cache.json")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--strategies", default=",".join(get_settings().strategies))
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    s = get_settings()
    set_default_config(TokenizerConfig.parse(s.bm25_tokenizer))
    init_db()
    embedder = get_embedder()
    state.store = IndexStore(s, embedder)
    retriever = Retriever(s, state.store, embedder)
    rewriter = QueryRewriter(s, AnswerGenerator(s))
    cache = Path(args.rewrite_cache)
    if cache.exists():
        rewriter.load_cache(json.loads(cache.read_text(encoding="utf-8")))

    with open(args.questions, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("query") and not r["id"].startswith("#")]

    # Truy vấn cho từng cách
    queries: dict[tuple[str, str], tuple[str, str]] = {}
    for r in rows:
        hist = [ChatTurn(question=r["history"])]
        queries[(r["id"], "none")] = (r["query"], r["query"])
        joined = f"{r['history']} {r['query']}"
        queries[(r["id"], "concat")] = (joined, joined)
        plan = rewriter.plan(r["query"], hist, rewrite=False)
        if plan.source == "llm":
            time.sleep(4)  # giãn cách: gói miễn phí giới hạn số lượt/phút
        if plan.source != "llm" and plan.source != "cache":
            print(f"CẢNH BÁO {r['id']}: không viết lại được, dùng fallback", file=sys.stderr)
        queries[(r["id"], "llm")] = (plan.bm25_query, plan.semantic_query)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rewriter.dump_cache(), ensure_ascii=False, indent=1), encoding="utf-8")

    out: list[dict] = []
    with SessionLocal() as db:
        state.store.load_all(db)
        for strategy in args.strategies.split(","):
            for method in METHODS:
                for r in rows:
                    bm25_q, sem_q = queries[(r["id"], method)]
                    res = retriever.search(
                        db, sem_q, strategy, args.mode, args.top_k, bm25_query=bm25_q, semantic_query=sem_q
                    )
                    m = score_query(res.hits, parse_units(r), args.top_k)
                    out.append({
                        "id": r["id"], "strategy": strategy, "method": method, "query_used": sem_q,
                        **{k: round(v, 4) for k, v in m.items()},
                        "top_pages": ";".join(f"{h.source}:{h.start_page}-{h.end_page}" for h in res.hits),
                    })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    summary = []
    print(f"{'strategy':<10}{'method':<8} n   P@k   R@k   Hit   MRR   nDCG")
    for strategy in args.strategies.split(","):
        for method in METHODS:
            rs = [x for x in out if x["strategy"] == strategy and x["method"] == method]
            row = {"strategy": strategy, "method": method, "n": len(rs),
                   **{m: round(statistics.mean(x[m] for x in rs), 4) for m in METRICS},
                   "missed": ";".join(x["id"] for x in rs if x["hit"] == 0)}
            summary.append(row)
            print(f"{strategy:<10}{method:<8}{len(rs):>2}  " + "  ".join(f"{row[m]:.2f}" for m in METRICS)
                  + f"  trượt: {row['missed'] or '—'}")
    with open(args.summary, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\nChi tiết: {args.out}\nTổng hợp: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
