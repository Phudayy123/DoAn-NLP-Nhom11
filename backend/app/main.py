from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import documents, search, stats
from .api.deps import require_api_key
from .config import get_settings
from sqlalchemy import update

from .db import SessionLocal, init_db
from .models import Document
from .services.embedding import get_embedder
from .services.index_store import IndexStore
from .services.llm import AnswerGenerator
from .services.nlp import TokenizerConfig, get_default_config, set_default_config
from .services.query_rewrite import QueryRewriter
from .services.reranker import get_reranker
from .services.retrieval import Retriever
from .state import state

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("app")


def _warmup(embedder) -> None:
    try:
        t0 = time.perf_counter()
        embedder.warmup()
        log.info("Đã tải và làm nóng model embedding (%.1f s)", time.perf_counter() - t0)
    except Exception:  # noqa: BLE001 — model sẽ được tải lại ở truy vấn đầu tiên
        log.exception("Warm-up model embedding thất bại")


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = get_settings()
    s.ensure_dirs()
    init_db()
    set_default_config(TokenizerConfig.parse(s.bm25_tokenizer))
    embedder = get_embedder()
    state.store = IndexStore(s, embedder)
    state.retriever = Retriever(s, state.store, embedder, get_reranker())
    state.generator = AnswerGenerator(s)
    state.rewriter = QueryRewriter(s, state.generator)
    with SessionLocal() as db:
        # Tác vụ nền không sống qua lần khởi động lại: tài liệu còn 'processing' là do bị gián đoạn
        n = db.execute(
            update(Document)
            .where(Document.status == "processing")
            .values(
                status="failed", error="Bị gián đoạn khi máy chủ dừng; bấm Index lại"
            )
        ).rowcount
        db.commit()
        if n:
            log.warning("Đã đánh dấu %s tài liệu bị gián đoạn là failed", n)
        state.store.load_all(db)
    # Tải model embedding ở luồng nền: /health trả lời ngay, còn câu hỏi đầu tiên không phải chờ load (~20 s với bge-m3)
    threading.Thread(target=_warmup, args=(embedder,), daemon=True, name="warmup").start()
    log.info("Sẵn sàng. strategies=%s llm=%s", s.strategies, state.generator.provider)
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title="Study Assistant — Hybrid RAG", version="1.0.0", lifespan=lifespan
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):  # noqa: ARG001
        log.exception("Lỗi không xử lý")
        return JSONResponse({"detail": "Lỗi máy chủ nội bộ"}, status_code=500)

    api = APIRouter(prefix="/api")

    @api.get("/health", tags=["health"])
    def health():
        return {
            "status": "ok",
            "llm_enabled": state.generator.enabled,
            "llm_provider": state.generator.provider,
            "embedding_model": s.embedding_model,
            # false trong ~20 s đầu sau khởi động (đang tải bge-m3): frontend chờ trước khi cho hỏi
            "model_ready": state.retriever.embedder.ready,
            "reranker_model": s.reranker_model or None,
            # mặc định của ô "Viết lại câu hỏi" trên giao diện (chỉ có tác dụng khi có LLM)
            "query_rewrite": s.query_rewrite and state.generator.enabled,
            "history_turns": s.history_turns,
            "bm25_tokenizer": str(get_default_config()),
            "strategies": s.strategies,
            "indexes": state.store.status(),
        }

    protected = APIRouter(dependencies=[Depends(require_api_key)])
    protected.include_router(documents.router)
    protected.include_router(search.router)
    protected.include_router(stats.router)
    api.include_router(protected)
    app.include_router(api)
    return app


app = create_app()
