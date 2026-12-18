export type Mode = "hybrid" | "semantic" | "bm25" | "rerank";

export interface DocumentOut {
  id: number;
  title: string;
  course: string | null;
  author: string | null;
  year: number | null;
  filename: string;
  num_pages: number;
  status: "processing" | "ready" | "failed";
  error: string | null;
  created_at: string;
}

export interface ChunkHit {
  chunk_id: number;
  text: string;
  document_id: number;
  document_title: string;
  source: string;
  page: number;
  start_page: number;
  end_page: number;
  section: string | null;
  strategy: string;
  score: number;
  bm25_rank: number | null;
  faiss_rank: number | null;
}

export interface Citation {
  ref: number;
  chunk_id: number;
  document_title: string;
  source: string;
  section: string | null;
  page: number;
  start_page?: number | null;
  end_page?: number | null;
}

export interface Timings {
  retrieval_ms: number;
  embed_ms?: number;
  search_ms?: number;
  rewrite_ms?: number;
  llm_ms: number;
  total_ms: number;
}

export interface SearchResponse {
  query: string;
  strategy: string;
  mode: Mode;
  top_k: number;
  hits: ChunkHit[];
  context_tokens: number;
  timings: Timings;
  rewritten_query?: string | null;
  keywords?: string | null;
}

export interface ChatResponse extends SearchResponse {
  answer: string;
  answer_mode: "llm" | "extractive";
  citations: Citation[];
  suggestions?: string[];
}

export interface SearchParams {
  query: string;
  strategy: string;
  mode: Mode;
  top_k: number;
  document_ids?: number[];
  history?: ChatTurn[];
  rewrite?: boolean;
}

export interface ChatTurn {
  question: string;
  answer: string;
}

export interface StrategyStats {
  strategy: string;
  num_chunks: number;
  avg_chars: number;
  min_chars: number;
  max_chars: number;
}

export interface Stats {
  num_documents: number;
  num_pages: number;
  strategies: StrategyStats[];
  avg_retrieval_ms: number | null;
  avg_context_tokens: number | null;
  num_queries: number;
}

export interface Health {
  status: string;
  llm_enabled: boolean;
  embedding_model: string;
  model_ready?: boolean;
  query_rewrite?: boolean;
  history_turns?: number;
  reranker_model: string | null;
  strategies: string[];
}
