"""Singleton của ứng dụng, khởi tạo trong lifespan (xem main.py)."""
from __future__ import annotations

from .services.index_store import IndexStore
from .services.llm import AnswerGenerator
from .services.retrieval import Retriever


class AppState:
    store: IndexStore
    retriever: Retriever
    generator: AnswerGenerator


state = AppState()
