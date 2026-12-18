import type {
  ChatResponse,
  DocumentOut,
  Health,
  SearchParams,
  SearchResponse,
  Stats,
} from "./types";

const BASE = "/api";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export const getApiKey = () => localStorage.getItem("apiKey") ?? "";

export function setApiKey(key: string) {
  if (key) localStorage.setItem("apiKey", key);
  else localStorage.removeItem("apiKey");
}

function headers(extra: Record<string, string> = {}): Record<string, string> {
  // Khoá API (nếu server bật APP_API_KEY) được người dùng nhập và lưu cục bộ, không build vào bundle.
  const key = localStorage.getItem("apiKey");
  return key ? { ...extra, "X-API-Key": key } : extra;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(BASE + path, {
    ...init,
    headers: headers(init.headers as Record<string, string>),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* body không phải JSON */
    }
    if (res.status === 401) detail += " — bấm nút \"API key\" ở góc trên để nhập khoá";
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/health"),
  listDocuments: () => request<DocumentOut[]>("/documents"),
  uploadDocument: (form: FormData) => request<DocumentOut>("/documents", { method: "POST", body: form }),
  deleteDocument: (id: number) => request<void>(`/documents/${id}`, { method: "DELETE" }),
  reindexDocument: (id: number) => request<DocumentOut>(`/documents/${id}/reindex`, { method: "POST" }),
  search: (p: SearchParams) => request<SearchResponse>("/search", json(p)),
  chat: (p: SearchParams) => request<ChatResponse>("/chat", json(p)),
  stats: () => request<Stats>("/stats"),
};
