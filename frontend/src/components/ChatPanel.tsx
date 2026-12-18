import { FormEvent, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { ChatResponse, ChatTurn, Mode, SearchResponse } from "../types";
import ChunkCard from "./ChunkCard";
import CitationList from "./CitationList";

type Result = ChatResponse | (SearchResponse & { answer?: undefined });

/** Một lượt hỏi: câu hỏi + kết quả (1 chiến lược, hoặc 2 khi so sánh). */
interface Turn {
  id: number;
  query: string;
  results: Result[];
}

export default function ChatPanel({
  strategies,
  rerankEnabled = false,
  modelReady = true,
  llmEnabled = false,
  rewriteDefault = false,
  historyTurns = 3,
}: {
  strategies: string[];
  rerankEnabled?: boolean;
  modelReady?: boolean;
  llmEnabled?: boolean;
  rewriteDefault?: boolean;
  historyTurns?: number;
}) {
  const [query, setQuery] = useState("");
  const [strategy, setStrategy] = useState(strategies[0] ?? "recursive");
  const [mode, setMode] = useState<Mode>("hybrid");
  const [topK, setTopK] = useState(3);
  const [compare, setCompare] = useState(false);
  const [rewrite, setRewrite] = useState(rewriteDefault);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Thân hàm phải trong ngoặc nhọn: effect không được trả về giá trị nào khác hàm dọn dẹp.
  // (scrollIntoView trên Chromium mới trả về Promise → React gọi nó như hàm cleanup → sập trang.)
  useEffect(() => {
    setRewrite(rewriteDefault);
  }, [rewriteDefault]);
  useEffect(() => {
    if (turns.length) bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  /** Lịch sử gửi kèm để hỏi tiếp: vài lượt gần nhất, lấy câu trả lời của cột đầu tiên. */
  function history(): ChatTurn[] {
    if (historyTurns <= 0) return [];
    return turns.slice(-historyTurns).map((t) => {
      const r = t.results[0] as ChatResponse | undefined;
      // Chỉ gửi câu trả lời thật của LLM; bản "trích đoạn" (khi LLM lỗi) chỉ là văn bản slide, gây nhiễu
      return { question: t.query, answer: r?.answer_mode === "llm" ? r.answer.slice(0, 2000) : "" };
    });
  }

  /** Gợi ý hỏi tiếp của lượt cuối (lấy từ cột đầu tiên khi so sánh hai chiến lược). */
  const lastTurn = turns[turns.length - 1];
  const suggestions = lastTurn ? ((lastTurn.results[0] as ChatResponse | undefined)?.suggestions ?? []) : [];

  async function run(e: FormEvent | null, withAnswer: boolean, override?: string) {
    e?.preventDefault();
    const q = (override ?? query).trim();
    if (!q || loading || !modelReady) return;
    setLoading(true);
    setError(null);
    try {
      const targets = compare ? strategies : [strategy];
      const call = withAnswer ? api.chat : api.search;
      const hist = history();
      const out = await Promise.all(
        targets.map((s) =>
          call({ query: q, strategy: s, mode, top_k: topK, history: hist, rewrite: llmEnabled && rewrite }),
        ),
      );
      setTurns((prev) => [...prev, { id: Date.now(), query: q, results: out }]);
      setQuery("");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section>
      {turns.length > 0 && (
        <div className="thread-head">
          <span className="muted small">
            {turns.length} lượt hỏi · câu hỏi tiếp theo được hiểu theo {Math.min(turns.length, historyTurns)} lượt gần
            nhất
          </span>
          <button type="button" onClick={() => setTurns([])} disabled={loading}>
            Hội thoại mới
          </button>
        </div>
      )}

      {turns.map((t) => (
        <div key={t.id} className="turn">
          <div className="question">{t.query}</div>
          <div className={t.results.length > 1 ? "grid2" : ""}>
            {t.results.map((r) => (
              <ResultCard key={r.strategy} r={r} />
            ))}
          </div>
        </div>
      ))}
      {suggestions.length > 0 && !loading && (
        <div className="suggestions">
          <span className="muted small">Gợi ý hỏi tiếp:</span>
          {suggestions.map((s) => (
            <button key={s} type="button" className="chip" disabled={!modelReady} onClick={() => run(null, true, s)}>
              {s}
            </button>
          ))}
        </div>
      )}
      <div ref={bottomRef} />

      {error && <div className="banner error">{error}</div>}

      <form className="card" onSubmit={(e) => run(e, true)}>
        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={
            turns.length
              ? `Hỏi tiếp, ví dụ: ${suggestions[0] ?? "Nó có nhược điểm gì?"}`
              : "Đặt câu hỏi về tài liệu, ví dụ: Tham số efConstruction của HNSW có giá trị bao nhiêu?"
          }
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
          <label className="check" title={llmEnabled ? "" : "Cần cấu hình LLM (GEMINI_API_KEY)"}>
            <input
              type="checkbox"
              checked={llmEnabled && rewrite}
              disabled={!llmEnabled}
              onChange={(e) => setRewrite(e.target.checked)}
            />
            Viết lại câu hỏi (LLM thêm từ khoá cho BM25)
          </label>
        </div>
        <div className="actions">
          <button type="submit" className="primary" disabled={loading || !modelReady || !query.trim()}>
            {loading ? "Đang xử lý…" : !modelReady ? "Đang tải mô hình…" : turns.length ? "Hỏi tiếp" : "Hỏi"}
          </button>
          <button
            type="button"
            disabled={loading || !modelReady || !query.trim()}
            onClick={() => run(null, false)}
          >
            Chỉ xem đoạn liên quan
          </button>
          <span className="muted small">
            {modelReady ? "Ctrl+Enter để gửi" : "Máy chủ vừa khởi động, đang nạp mô hình embedding…"}
          </span>
        </div>
      </form>
    </section>
  );
}

function ResultCard({ r }: { r: Result }) {
  return (
    <div className="card result">
      <h3>
        Chunking: {r.strategy} · {r.mode}
      </h3>
      {(r.rewritten_query || r.keywords) && (
        <div className="rewrite small">
          {r.rewritten_query && (
            <div>
              <span className="muted">Câu hỏi được hiểu là:</span> {r.rewritten_query}
            </div>
          )}
          {r.keywords && (
            <div>
              <span className="muted">Từ khoá thêm cho BM25:</span> {r.keywords}
            </div>
          )}
        </div>
      )}
      {r.answer !== undefined && (
        <>
          <div className="answer">{r.answer}</div>
          <CitationList citations={(r as ChatResponse).citations} />
        </>
      )}
      <p className="muted small">
        Truy xuất {r.timings.retrieval_ms} ms
        {r.timings.embed_ms
          ? ` (mã hoá câu hỏi ${r.timings.embed_ms} ms · tìm kiếm ${r.timings.search_ms ?? 0} ms)`
          : ""}
        {r.timings.rewrite_ms ? ` · viết lại câu hỏi ${r.timings.rewrite_ms} ms` : ""}
        {r.timings.llm_ms ? ` · LLM ${r.timings.llm_ms} ms` : ""} · ~{r.context_tokens} token context
      </p>
      <h4>Top-{r.top_k} đoạn liên quan</h4>
      {r.hits.length === 0 && <p className="muted">Không tìm thấy đoạn phù hợp. Hãy tải tài liệu lên trước.</p>}
      {r.hits.map((h, i) => (
        <ChunkCard key={h.chunk_id} hit={h} index={i} />
      ))}
    </div>
  );
}
