import { FormEvent, useState } from "react";
import { api } from "../api";
import type { ChatResponse, Mode, SearchResponse } from "../types";
import ChunkCard from "./ChunkCard";
import CitationList from "./CitationList";

type Result = ChatResponse | (SearchResponse & { answer?: undefined });

export default function ChatPanel({
  strategies,
  rerankEnabled = false,
}: {
  strategies: string[];
  rerankEnabled?: boolean;
}) {
  const [query, setQuery] = useState("");
  const [strategy, setStrategy] = useState(strategies[0] ?? "recursive");
  const [mode, setMode] = useState<Mode>("hybrid");
  const [topK, setTopK] = useState(3);
  const [compare, setCompare] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<Result[]>([]);

  async function run(e: FormEvent | null, withAnswer: boolean) {
    e?.preventDefault();
    if (!query.trim() || loading) return;
    setLoading(true);
    setError(null);
    try {
      const targets = compare ? strategies : [strategy];
      const call = withAnswer ? api.chat : api.search;
      const out = await Promise.all(
        targets.map((s) => call({ query: query.trim(), strategy: s, mode, top_k: topK })),
      );
      setResults(out);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section>
      <form className="card" onSubmit={(e) => run(e, true)}>
        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Đặt câu hỏi về tài liệu, ví dụ: Gradient Descent cập nhật tham số như thế nào?"
          rows={3}
          maxLength={2000}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(null, true);
          }}
        />
        <div className="controls">
          <label>
            Chunking
            <select value={strategy} onChange={(e) => setStrategy(e.target.value)} disabled={compare}>
              {strategies.map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
          </label>
          <label>
            Retrieval
            <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
              <option value="hybrid">Hybrid (BM25 + FAISS + RRF)</option>
              {rerankEnabled && <option value="rerank">Hybrid + Rerank (cross-encoder, chậm hơn)</option>}
              <option value="semantic">Semantic (FAISS)</option>
              <option value="bm25">Keyword (BM25)</option>
            </select>
          </label>
          <label>
            Top-K
            <select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
              {[1, 3, 5, 8].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} />
            So sánh các chiến lược chunking
          </label>
        </div>
        <div className="actions">
          <button type="submit" className="primary" disabled={loading || !query.trim()}>
            {loading ? "Đang xử lý…" : "Hỏi"}
          </button>
          <button type="button" disabled={loading || !query.trim()} onClick={() => run(null, false)}>
            Chỉ xem đoạn liên quan
          </button>
          <span className="muted small">Ctrl+Enter để gửi</span>
        </div>
      </form>

      {error && <div className="banner error">{error}</div>}

      <div className={compare && results.length > 1 ? "grid2" : ""}>
        {results.map((r) => (
          <div key={r.strategy} className="card result">
            <h3>
              Chunking: {r.strategy} · {r.mode}
            </h3>
            {r.answer !== undefined && (
              <>
                <div className="answer">{r.answer}</div>
                <CitationList citations={(r as ChatResponse).citations} />
              </>
            )}
            <p className="muted small">
              Truy xuất {r.timings.retrieval_ms} ms
              {r.timings.llm_ms ? ` · LLM ${r.timings.llm_ms} ms` : ""} · ~{r.context_tokens} token context
            </p>
            <h4>Top-{r.top_k} đoạn liên quan</h4>
            {r.hits.length === 0 && <p className="muted">Không tìm thấy đoạn phù hợp. Hãy tải tài liệu lên trước.</p>}
            {r.hits.map((h, i) => (
              <ChunkCard key={h.chunk_id} hit={h} index={i} />
            ))}
          </div>
        ))}
      </div>
    </section>
  );
}
