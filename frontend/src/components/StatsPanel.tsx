import { useEffect, useState } from "react";
import { api } from "../api";
import type { Stats } from "../types";

export default function StatsPanel() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.stats().then(setStats).catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <div className="banner error">{error}</div>;
  if (!stats) return <p className="muted">Đang tải…</p>;

  return (
    <section>
      <div className="card">
        <h3>Tổng quan</h3>
        <p>
          {stats.num_documents} tài liệu · {stats.num_pages} trang · {stats.num_queries} truy vấn
          {stats.avg_retrieval_ms !== null && ` · TB ${stats.avg_retrieval_ms} ms/truy xuất`}
          {stats.avg_context_tokens !== null && ` · TB ~${stats.avg_context_tokens} token context`}
        </p>
      </div>
      <div className="card">
        <h3>Chiến lược chunking</h3>
        <table>
          <thead>
            <tr>
              <th>Chiến lược</th>
              <th>Số chunk</th>
              <th>Độ dài TB (ký tự)</th>
              <th>Nhỏ nhất</th>
              <th>Lớn nhất</th>
            </tr>
          </thead>
          <tbody>
            {stats.strategies.map((s) => (
              <tr key={s.strategy}>
                <td>{s.strategy}</td>
                <td>{s.num_chunks}</td>
                <td>{s.avg_chars}</td>
                <td>{s.min_chars}</td>
                <td>{s.max_chars}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">
          Chỉ số Precision@3 / Recall@3 / MRR được tính bằng <code>python -m eval.run_eval</code>.
        </p>
      </div>
    </section>
  );
}
