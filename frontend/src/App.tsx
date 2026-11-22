import { useEffect, useState } from "react";
import { api } from "./api";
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

  useEffect(() => {
    api.health().then(setHealth).catch((e: Error) => setError(e.message));
  }, []);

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
      </header>

      {error && <div className="banner error">Không kết nối được máy chủ: {error}</div>}

      <main>
        {tab === "chat" && <ChatPanel strategies={health?.strategies ?? ["recursive", "fixed"]} />}
        {tab === "docs" && <DocumentsPanel />}
        {tab === "stats" && <StatsPanel />}
      </main>
    </div>
  );
}
