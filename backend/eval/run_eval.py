"""Đánh giá Retrieval trên tập câu hỏi CSV.

Chạy (từ thư mục backend):
    python -m eval.run_eval --questions eval/questions.csv --top-k 3

Cột CSV: id, query, type (keyword|semantic|multi), gt_source, gt_pages, gt_section
 - gt_source: tên file (hoặc một phần tên file) chứa đáp án
 - gt_pages : các trang đáp án, ngăn cách bằng ';' (vd "27;28"). Chunk trúng nếu khoảng
              [start_page, end_page] của nó chứa trang đó. Câu hỏi nhiều tài liệu: "Buoi_7:41;Buoi_9:44"
 - gt_section: (tuỳ chọn) chuỗi con của section; dùng khi không có gt_pages
Dòng có id bắt đầu bằng '#' bị bỏ qua.

Chỉ số: Precision@k, Recall@k, Hit@k, MRR, nDCG@k, thời gian truy vấn, số token context.
Recall@k = tỉ lệ "đơn vị đáp án" (trang/section) được phủ bởi top-k chunk.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.services.embedding import get_embedder
from app.services.index_store import IndexStore
from app.services.llm import AnswerGenerator
from app.services.nlp import TokenizerConfig, set_default_config
from app.services.query_rewrite import QueryPlan, QueryRewriter
from app.services.reranker import get_reranker
from app.services.retrieval import Retriever
from app.state import state
from eval.metrics import parse_units, score_query


def _rewrite_all(s, rows: list[dict], cache_path: str) -> dict[str, QueryPlan]:
    """Viết lại toàn bộ câu hỏi trước khi đo (giãn cách để tránh giới hạn tốc độ của gói miễn phí)."""
    gen = AnswerGenerator(s)
    rw = QueryRewriter(s, gen)
    path = Path(cache_path)
    if path.exists():
        rw.load_cache(json.loads(path.read_text(encoding="utf-8")))
    plans: dict[str, QueryPlan] = {}
    failed = []
    for r in rows:
        plan = rw.plan(r["query"], [], rewrite=True)
        if plan.source == "llm":
            time.sleep(4)
        if not plan.keywords:
            failed.append(r["id"])
        plans[r["id"]] = plan
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rw.dump_cache(), ensure_ascii=False, indent=1), encoding="utf-8")
    if failed:
        print(f"CẢNH BÁO: không viết lại được {len(failed)} câu (dùng câu gốc): {', '.join(failed)}", file=sys.stderr)
    return plans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.csv")
    ap.add_argument("--out", default="eval/results.csv")
    ap.add_argument("--summary", default="eval/summary.csv")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--strategies", default=",".join(get_settings().strategies))
    ap.add_argument("--modes", default="bm25,semantic,hybrid,rerank")
    ap.add_argument("--tokenizer", default=None, help="cờ BM25: norm,fold,stop,bigram,segment (mặc định lấy từ BM25_TOKENIZER)")
    ap.add_argument("--rewrite", action="store_true", help="viết lại câu hỏi bằng LLM (thêm từ khoá cho BM25)")
    ap.add_argument(
        "--rewrite-cache",
        default="eval/ket_qua/rewrite_cache.json",
        help="cache câu viết lại: lần chạy sau dùng lại, kết quả tái lập được và không tốn lượt gọi API",
    )
    args = ap.parse_args()
    # Console Windows (cp1252) không in được tiếng Việt
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    s = get_settings()
    set_default_config(TokenizerConfig.parse(args.tokenizer if args.tokenizer is not None else s.bm25_tokenizer))
    init_db()
    embedder = get_embedder()
    state.store = IndexStore(s, embedder)
    reranker = get_reranker()
    modes = [m for m in args.modes.split(",") if m]
    if "rerank" in modes and not reranker.enabled:
        if args.modes != ap.get_default("modes"):  # chỉ báo khi người dùng chủ động yêu cầu
            print("RERANKER_MODEL rỗng → bỏ qua mode rerank", file=sys.stderr)
        modes.remove("rerank")
    state.retriever = Retriever(s, state.store, embedder, reranker)
    with SessionLocal() as db:
        state.store.load_all(db)
        # Warm-up: tải model trước khi đo, để lần truy vấn đầu không gánh thời gian load (~vài giây)
        embedder.encode_query("warmup")
        if "rerank" in modes:
            reranker.warmup()
            reranker.score("warmup", ["warmup"])

        with open(args.questions, encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if not (r.get("id") or "").startswith("#") and r.get("query")]
        if not rows:
            print("Không có câu hỏi nào trong", args.questions, file=sys.stderr)
            return 1

        plans = {r["id"]: QueryPlan(bm25_query=r["query"], semantic_query=r["query"]) for r in rows}
        if args.rewrite:
            plans = _rewrite_all(s, rows, args.rewrite_cache)

        per_query: list[dict] = []
        for strategy in args.strategies.split(","):
            for mode in modes:
                for r in rows:
                    units = parse_units(r)
                    plan = plans[r["id"]]
                    # đo thời gian như một câu hỏi mới: không dùng vector đã cache từ mode/strategy trước
                    embedder.clear_query_cache()
                    res = state.retriever.search(
                        db, r["query"], strategy, mode, args.top_k,
                        bm25_query=plan.bm25_query, semantic_query=plan.semantic_query,
                    )
                    m = score_query(res.hits, units, args.top_k)
                    per_query.append(
                        {
                            "id": r["id"],
                            "type": r.get("type", ""),
                            "strategy": strategy,
                            "mode": mode,
                            "query": r["query"],
                            **{k: round(v, 4) for k, v in m.items()},
                            "retrieval_ms": res.retrieval_ms,
                            "context_tokens": res.context_tokens,
                            "top_pages": ";".join(f"{h.source}:{h.page}" for h in res.hits),
                            **({"keywords": plan.keywords or ""} if args.rewrite else {}),
                        }
                    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_query[0]))
        w.writeheader()
        w.writerows(per_query)

    metrics = ["precision", "recall", "hit", "mrr", "ndcg", "retrieval_ms", "context_tokens"]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in per_query:
        groups[(r["strategy"], r["mode"], "ALL")].append(r)
        groups[(r["strategy"], r["mode"], r["type"])].append(r)

    summary = [
        {
            "strategy": st,
            "mode": mode,
            "type": typ,
            "n": len(rs),
            **{
                f"{'P' if m == 'precision' else 'R' if m == 'recall' else m}@{args.top_k}"
                if m in ("precision", "recall", "hit", "ndcg")
                else m: round(statistics.mean(x[m] for x in rs), 4)
                for m in metrics
            },
        }
        for (st, mode, typ), rs in sorted(groups.items())
    ]
    with open(args.summary, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print(f"{'strategy':<10}{'mode':<10}{'type':<10}{'n':>3}  P@k   R@k   Hit   MRR   nDCG  ms")
    for r in summary:
        if r["type"] != "ALL":
            continue
        ks = [k for k in r if k.startswith(("P@", "R@", "hit@", "ndcg@"))]
        print(
            f"{r['strategy']:<10}{r['mode']:<10}{r['type']:<10}{r['n']:>3}  "
            + "  ".join(f"{r[k]:.2f}" for k in ks[:2])
            + f"  {r[ks[2]]:.2f}  {r['mrr']:.2f}  {r[ks[3]]:.2f}  {r['retrieval_ms']:.1f}"
        )
    print(f"\nChi tiết: {args.out}\nTổng hợp: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
