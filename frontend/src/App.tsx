import { useEffect, useState } from "react";
import { api, getApiKey, setApiKey } from "./api";
import ChatPanel from "./components/ChatPanel";
import DocumentsPanel from "./components/DocumentsPanel";
import StatsPanel from "./components/StatsPanel";
import type { Health } from "./types";

type Tab = "chat" | "docs" | "stats";

const TABS: { id: Tab; label: string }[] = [
  { id: "chat", label: "Hỏi đáp" },
  { id: "docs", label: "Tài liệu" },
  { id: "stats", label: "Thống kê" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [apiKey, setApiKeyState] = useState(getApiKey);

  function editApiKey() {
    // Khoá chỉ lưu trong trình duyệt này (localStorage), không build vào bundle
    const key = window.prompt("Nhập API key (để trống để xoá):", getApiKey());
    if (key === null) return;
    setApiKey(key.trim());
    setApiKeyState(key.trim());
  }

  useEffect(() => {
    // Sau khi khởi động, backend tải model embedding ở nền (~20 s với bge-m3):
    // hỏi lại /health đến khi model_ready để không gửi câu hỏi phải chờ tải model.
    let timer: number | undefined;
    let cancelled = false;
    const poll = () =>
      api
        .health()
        .then((h) => {
          if (cancelled) return;
          setHealth(h);
          setError(null);
          if (h.model_ready === false) timer = window.setTimeout(poll, 2000);
        })
        .catch((e: Error) => !cancelled && setError(e.message));
    poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  const modelReady = health?.model_ready !== false;

  return (
    <div className="app">
      <header className="topbar">
        <h1>Trợ lý tài liệu học tập</h1>
        <nav role="tablist">
          {TABS.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={tab === t.id}
              className={tab === t.id ? "tab active" : "tab"}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
        <span className="muted small">
          {health ? (health.llm_enabled ? "LLM: bật" : "LLM: tắt (chế độ trích đoạn)") : ""}
        </span>
        <button type="button" className="tab" onClick={editApiKey} title="Khoá X-API-Key khi máy chủ bật APP_API_KEY">
          {apiKey ? "API key ✓" : "API key"}
        </button>
      </header>

      {error && <div className="banner error">Không kết nối được máy chủ: {error}</div>}

      {/* đổi khoá → dựng lại các panel để tải lại dữ liệu với khoá mới */}
      <main key={apiKey}>
        {tab === "chat" && (
          <ChatPanel
            strategies={health?.strategies ?? ["recursive", "fixed"]}
            rerankEnabled={Boolean(health?.reranker_model)}
            modelReady={modelReady}
            llmEnabled={Boolean(health?.llm_enabled)}
            rewriteDefault={Boolean(health?.query_rewrite)}
            historyTurns={health?.history_turns ?? 3}
          />
        )}
        {tab === "docs" && <DocumentsPanel />}
        {tab === "stats" && <StatsPanel />}
      </main>
    </div>
  );
}
