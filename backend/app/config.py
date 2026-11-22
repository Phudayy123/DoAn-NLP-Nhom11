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
            "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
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

    # LLM: "auto" = Gemini nếu có GEMINI_API_KEY, ngược lại Anthropic nếu có ANTHROPIC_API_KEY
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-sonnet-5-5"))  # Anthropic
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "2048")))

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

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
