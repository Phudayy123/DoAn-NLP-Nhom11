"""Cấu hình ứng dụng, đọc từ biến môi trường (không hard-code secret)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]  # thư mục gốc dự án


def _env_list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", BASE_DIR / "data")))
    database_url: str = ""  # đặt trong __post_init__
    cors_origins: list[str] = field(
        default_factory=lambda: _env_list("CORS_ORIGINS", "http://localhost:5173")
    )
    app_api_key: str = field(default_factory=lambda: os.getenv("APP_API_KEY", ""))

    # Upload
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "50")))

    # Embedding
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            # bge-m3: semantic tốt hơn rõ trên tài liệu tiếng Việt (xem README); bản nhẹ: intfloat/multilingual-e5-small
            "EMBEDDING_MODEL", "BAAI/bge-m3"
        )
    )

    # Chunking
    strategies: list[str] = field(
        default_factory=lambda: _env_list("CHUNK_STRATEGIES", "fixed,recursive")
    )
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120")))

    # Tiền xử lý cho BM25: danh sách cờ trong {norm,fold,stop,bigram,segment}, rỗng = baseline
    bm25_tokenizer: str = field(default_factory=lambda: os.getenv("BM25_TOKENIZER", ""))

    # Retrieval
    candidates_n: int = field(default_factory=lambda: int(os.getenv("CANDIDATES_N", "8")))
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    default_top_k: int = field(default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "3")))
    # Trọng số từng nhánh trong RRF (1, 1 = RRF gốc). Thử w_bm25 0.5–0.8 trên bộ eval: không cải thiện
    # (fixed: Hit@3 0.91 → 0.82) nên giữ 1, 1 (eval/ket_qua/sweep_bgem3.csv).
    rrf_w_bm25: float = field(default_factory=lambda: float(os.getenv("RRF_W_BM25", "1.0")))
    rrf_w_semantic: float = field(default_factory=lambda: float(os.getenv("RRF_W_SEMANTIC", "1.0")))
    # Nhân điểm chunk đầu tiên của mỗi tài liệu (trang bìa) với hệ số này; 1 = tắt.
    # 0.5 giúp bộ 22 câu (Hybrid fixed Hit@3 0.91 → 1.00) nhưng làm giảm bộ kiểm tra riêng
    # (MRR 0.80 → 0.73, câu có đáp án ở slide "Mục tiêu" trong chunk đầu); gộp 32 câu gần như hoà → tắt.
    cover_penalty: float = field(default_factory=lambda: float(os.getenv("COVER_PENALTY", "1.0")))
    # Bỏ chunk trùng trang với chunk đã chọn khi tỉ lệ trùng >= ngưỡng (0 = tắt).
    # Thử 0.5: P@3 fixed giảm 0.52 → 0.44 nên mặc định tắt.
    dedup_overlap: float = field(default_factory=lambda: float(os.getenv("DEDUP_OVERLAP", "0")))
    # Rerank (mode "rerank"): rỗng = tắt. Thử nghiệm: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
    # (trên bộ eval hiện tại không cải thiện so với hybrid mà chậm ~12x, nên mặc định tắt)
    reranker_model: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", ""))
    rerank_candidates: int = field(default_factory=lambda: int(os.getenv("RERANK_CANDIDATES", "20")))

    # Viết lại câu hỏi bằng LLM trước khi truy xuất (thêm từ khoá cho BM25). Request có thể bật/tắt riêng.
    query_rewrite: bool = field(
        default_factory=lambda: os.getenv("QUERY_REWRITE", "false").lower() in ("1", "true", "yes", "on")
    )
    # Hỏi tiếp: số lượt hỏi–đáp gần nhất dùng để hiểu câu hỏi mới (0 = bỏ qua lịch sử)
    history_turns: int = field(default_factory=lambda: int(os.getenv("HISTORY_TURNS", "3")))
    rewrite_timeout_s: float = field(default_factory=lambda: float(os.getenv("REWRITE_TIMEOUT_S", "15")))

    # LLM: "auto" = Gemini nếu có GEMINI_API_KEY, ngược lại Anthropic nếu có ANTHROPIC_API_KEY
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-sonnet-5-5"))  # Anthropic
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "2048")))
    # Tổng thời gian tối đa cho một lần trả lời bằng LLM (kể cả thử lại); phải < proxy_read_timeout của nginx
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "45")))

    @property
    def provider(self) -> str:
        """Nhà cung cấp LLM đang dùng: gemini | anthropic | none."""
        p = self.llm_provider
        if p == "gemini":
            return "gemini" if self.gemini_api_key else "none"
        if p == "anthropic":
            return "anthropic" if self.anthropic_api_key else "none"
        if self.gemini_api_key:
            return "gemini"
        return "anthropic" if self.anthropic_api_key else "none"

    def __post_init__(self) -> None:
        url = os.getenv("DATABASE_URL") or f"sqlite:///{Path(self.data_dir) / 'app.db'}"
        object.__setattr__(self, "database_url", url)
        object.__setattr__(self, "data_dir", Path(self.data_dir))

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "indexes"

    def resolve_upload(self, stored_path: str) -> Path:
        """Đường dẫn file đã upload. DB lưu tương đối ("uploads/x.pdf") để chuyển được giữa
        Windows và Docker; bản ghi cũ lưu tuyệt đối thì vẫn đọc, nếu không còn thì tìm theo tên file."""
        p = Path(stored_path.replace("\\", "/"))
        if not p.is_absolute() and ":" not in stored_path and not stored_path.startswith(("/", "\\")):
            return self.data_dir / p
        if p.exists():
            return p
        return self.upload_dir / p.name

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
