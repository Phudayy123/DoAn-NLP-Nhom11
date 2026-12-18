"""Test các thành phần thuần (không cần FAISS / model / DB)."""
import pytest

from app.services.bm25 import BM25Index, tokenize
from app.services.chunking import (
    build_corpus,
    chunk_pages,
    fixed_spans,
    recursive_spans,
)
from app.services.cleaning import clean_text
from app.services.fusion import estimate_tokens, rrf_fuse
from app.services.pdf_loader import PageText
from app.services.sections import detect_headings, section_at


# ------------------------------------------------------------- cleaning
def test_clean_hyphen_and_spaces():
    out = clean_text("Machine   learning is repre-\nsentation   learning.\n\n\n\nNext   para")
    assert "representation learning." in out
    assert "  " not in out
    assert "\n\n\n" not in out


def test_clean_joins_wrapped_lines_but_keeps_headings():
    out = clean_text("3.2 Gradient Descent\nupdates the parameters along\nthe negative gradient.")
    lines = out.split("\n")
    assert lines[0] == "3.2 Gradient Descent"
    assert lines[1] == "updates the parameters along the negative gradient."


# ------------------------------------------------------------- sections
def test_detect_headings_vi_en():
    text = "Chương 3: Tối ưu hoá\nnội dung\n3.2 Gradient Descent\nabc\nĐiều 12. Công nhận tốt nghiệp\nxyz"
    heads = [h for _, h in detect_headings(text)]
    assert heads == ["Chương 3: Tối ưu hoá", "3.2 Gradient Descent", "Điều 12. Công nhận tốt nghiệp"]
    off = text.index("abc")
    assert section_at(detect_headings(text), off) == "3.2 Gradient Descent"


# ------------------------------------------------------------- chunking
LOREM = " ".join(f"từ{i}" for i in range(600))


@pytest.mark.parametrize("fn", [fixed_spans, recursive_spans])
def test_spans_cover_text_and_respect_size(fn):
    spans = fn(LOREM, 300, 50)
    assert spans[0].start == 0
    assert spans[-1].end == len(LOREM)
    for a, b in zip(spans, spans[1:]):
        assert b.start <= a.end  # không có khoảng trống
        assert b.start > a.start  # luôn tiến lên
    assert all(s.end - s.start <= 300 for s in spans)


def test_fixed_does_not_cut_words():
    for s in fixed_spans(LOREM, 300, 50)[1:-1]:
        assert LOREM[s.start - 1].isspace()


def test_recursive_prefers_paragraph_boundaries():
    para = ("Câu một. " * 20).strip()
    text = f"{para}\n\n{para}\n\n{para}"
    spans = recursive_spans(text, len(para) + 10, 0)
    assert len(spans) == 3
    assert all(text[s.start : s.end].strip() == para for s in spans)


def test_invalid_params():
    with pytest.raises(ValueError):
        fixed_spans("abc", 50, 10)
    with pytest.raises(ValueError):
        recursive_spans("abc" * 100, 200, 150)


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_pages_sections_metadata(strategy):
    p1 = "Chương 1: Mở đầu\n" + "Nội dung trang một. " * 40
    p2 = "1.1 Khái niệm\n" + "Nội dung trang hai. " * 40
    chunks = chunk_pages([PageText(1, p1), PageText(2, p2), PageText(3, "")], strategy, 300, 40)
    assert chunks[0].page == 1 and chunks[0].section == "Chương 1: Mở đầu"
    assert chunks[-1].page == 2 and chunks[-1].section == "1.1 Khái niệm"
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert any(c.start_page != c.end_page for c in chunks) or len(chunks) > 1
    assert all(c.char_len == len(c.text) for c in chunks)


def test_build_corpus_page_lookup_skips_empty_pages():
    corp = build_corpus([PageText(1, "aaa"), PageText(2, ""), PageText(3, "bbb")])
    assert corp.text == "aaa\n\nbbb"
    assert corp.page_at(0) == 1
    assert corp.page_at(corp.text.index("bbb")) == 3


# ----------------------------------------------------------------- BM25
def test_bm25_ranks_keyword_match_first():
    texts = [
        "Gradient descent cập nhật tham số theo hướng ngược gradient",
        "Mạng nơ-ron tích chập dùng cho ảnh",
        "Quyết định số 123/QĐ-ĐHGTVT quy định học phí",
    ]
    idx = BM25Index([10, 20, 30], texts)
    assert idx.search("gradient descent", 3)[0][0] == 10
    assert idx.search("123/QĐ-ĐHGTVT", 3)[0][0] == 30
    assert idx.search("không-có-từ-này", 3) == []
    assert [c for c, _ in idx.search("gradient", 3, allowed={20, 30})] == []


def test_tokenize_keeps_vietnamese_diacritics():
    assert tokenize("Tối ưu Hoá 2026") == ["tối", "ưu", "hoá", "2026"]


# ------------------------------------------------------------------ RRF
def test_rrf_consensus_wins():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [c for c, _ in fused]
    assert ids[:2] == [1, 3]  # xuất hiện ở cả hai danh sách
    assert set(ids) == {1, 2, 3, 4}


def test_rrf_scores_formula_and_empty():
    fused = dict(rrf_fuse([[7], [7]], k=60))
    assert fused[7] == pytest.approx(2 / 61)
    assert rrf_fuse([[], []]) == []
    assert rrf_fuse([[5], []])[0][0] == 5


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 35) == 10


# ---------------------------------------------------------- eval metrics
from dataclasses import dataclass  # noqa: E402

from eval.metrics import parse_units, score_query  # noqa: E402


@dataclass
class _H:
    source: str
    start_page: int
    end_page: int
    section: str | None = None
    document_title: str = ""


def test_parse_units_default_and_prefixed():
    assert parse_units({"gt_source": "Buoi_7", "gt_pages": "11;29"}) == [("buoi_7", "p", "11"), ("buoi_7", "p", "29")]
    assert parse_units({"gt_source": "", "gt_pages": "Buoi_7:41;Buoi_9:44"}) == [
        ("buoi_7", "p", "41"),
        ("buoi_9", "p", "44"),
    ]
    assert parse_units({"gt_source": "a", "gt_section": "3.2"}) == [("a", "s", "3.2")]


def test_score_query_multi_source_and_bounds():
    units = parse_units({"gt_pages": "Buoi_7:41;Buoi_9:44"})
    hits = [_H("Slide_Buoi_7.pdf", 40, 42), _H("Slide_Buoi_9.pdf", 10, 11), _H("Slide_Buoi_7.pdf", 41, 41)]
    m = score_query(hits, units, 3)
    assert m["recall"] == 0.5 and m["hit"] == 1.0 and m["mrr"] == 1.0
    assert m["precision"] == pytest.approx(2 / 3)
    assert 0 <= m["ndcg"] <= 1.0
    # sai tài liệu thì không trúng dù đúng trang
    assert score_query([_H("Slide_Buoi_9.pdf", 41, 41)], units[:1], 1)["hit"] == 0.0


def test_slide_deck_sections():
    pages = [PageText(i, f"PHA {i}\nTiêu đề {i}\n• nội dung slide số {i} " + "x" * 50) for i in range(1, 13)]
    chunks = chunk_pages(pages, "recursive", 300, 40)
    assert chunks[0].section == "PHA 1 – Tiêu đề 1"
    assert all(c.section for c in chunks)


# ---------------------------------------------------------------- Gemini
import json as _json  # noqa: E402

from app.config import Settings  # noqa: E402
from app.services.llm import build_gemini_request, parse_gemini_response  # noqa: E402


def test_gemini_request_shape_and_key_not_in_url():
    url, headers, body = build_gemini_request("gemini-3.1-flash-lite", "SECRET", "sys", "hỏi", 512)
    assert url.endswith("/models/gemini-3.1-flash-lite:generateContent")
    assert "SECRET" not in url and headers["x-goog-api-key"] == "SECRET"
    data = _json.loads(body)
    assert data["systemInstruction"]["parts"][0]["text"] == "sys"
    assert data["contents"][0]["parts"][0]["text"] == "hỏi"
    assert data["generationConfig"]["maxOutputTokens"] == 512


def test_parse_gemini_response():
    ok = {"candidates": [{"content": {"parts": [{"text": "A [1]"}, {"text": " B"}]}}]}
    assert parse_gemini_response(ok) == "A [1] B"
    thought = {"candidates": [{"content": {"parts": [{"text": "nghĩ", "thought": True}, {"text": "đáp"}]}}]}
    assert parse_gemini_response(thought) == "đáp"
    assert parse_gemini_response({}) == ""
    assert parse_gemini_response({"candidates": [{"finishReason": "SAFETY"}]}) == ""


def test_provider_selection(monkeypatch):
    for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    assert Settings().provider == "none"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert Settings().provider == "anthropic"
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    assert Settings().provider == "gemini"  # auto ưu tiên Gemini
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert Settings().provider == "anthropic"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY")
    assert Settings().provider == "none"


# ------------------------------------------------------------------- NLP
from app.services.nlp import (  # noqa: E402
    TokenizerConfig,
    fold_accents,
    make_tokenizer,
    normalize_tone_marks,
)


def test_tone_mark_normalization():
    assert normalize_tone_marks("hoá thuý khoẻ toà") == "hóa thúy khỏe tòa"
    assert normalize_tone_marks("quý quỳnh") == "quý quỳnh"  # "qu" là phụ âm đầu, không đổi
    assert normalize_tone_marks("hóa") == "hóa"  # đã đúng kiểu mới thì giữ nguyên


def test_fold_accents():
    assert fold_accents("Tìm kiếm đồ thị") == "Tim kiem do thi"
    assert fold_accents("embedding 2026") == "embedding 2026"


def test_tokenizer_flags():
    q = "Tại sao phải chuẩn hoá vector của ảnh?"
    assert make_tokenizer(TokenizerConfig.parse(""))(q) == ["tại", "sao", "phải", "chuẩn", "hoá", "vector", "của", "ảnh"]
    assert make_tokenizer(TokenizerConfig.parse("stop"))(q) == ["phải", "chuẩn", "hoá", "vector", "ảnh"]
    assert make_tokenizer(TokenizerConfig.parse("norm,stop"))(q)[2] == "hóa"
    assert make_tokenizer(TokenizerConfig.parse("fold,stop"))(q) == ["phai", "chuan", "hoa", "vector", "anh"]
    bi = make_tokenizer(TokenizerConfig.parse("stop,bigram"))(q)
    assert "chuẩn_hoá" in bi and "hoá_vector" in bi and len(bi) == 5 + 4


def test_tokenizer_parse_validation_and_str():
    assert str(TokenizerConfig.parse("stop+bigram")) == "stop+bigram"
    assert str(TokenizerConfig.parse("")) == "base"
    with pytest.raises(ValueError):
        TokenizerConfig.parse("stemming")


def test_bm25_with_fold_matches_unaccented_query():
    texts = ["Tìm kiếm ảnh bằng tiếng Việt", "Mạng nơ-ron tích chập"]
    plain = BM25Index([1, 2], texts)
    folded = BM25Index([1, 2], texts, tokenizer=make_tokenizer(TokenizerConfig.parse("fold")))
    assert plain.search("tim kiem anh", 2) == []
    assert folded.search("tim kiem anh", 2)[0][0] == 1


def test_segment_flag_falls_back_without_library():
    tok = make_tokenizer(TokenizerConfig.parse("segment"))
    assert tok("tìm kiếm ảnh")  # không lỗi dù chưa cài pyvi/underthesea


# ------------------------------------------------------------ nâng cấp v1.1
def test_source_match_respects_number_boundary():
    unit = parse_units({"gt_source": "Buoi_1", "gt_pages": "5"})[0]
    assert score_query([_H("Slide_Buoi_1_Intro.pdf", 5, 5)], [unit], 1)["hit"] == 1.0
    # "buoi_1" không được khớp nhầm "buoi_10"
    assert score_query([_H("Slide_Buoi_10_App.pdf", 5, 5)], [unit], 1)["hit"] == 0.0


class _FakeEmbedder:
    def __init__(self, name="fake-a", dim=4):
        self.model_name, self.dim = name, dim

    def encode_passages(self, texts):
        import numpy as np

        v = np.zeros((len(texts), self.dim), dtype="float32")
        v[:, 0] = 1.0
        return v


def test_index_store_rebuilds_when_embedding_model_changes(tmp_path):
    from types import SimpleNamespace

    from app.services.index_store import IndexStore

    settings = SimpleNamespace(index_dir=tmp_path)
    rows = [SimpleNamespace(id=i, document_id=1, text=f"t{i}") for i in (3, 7)]
    a = IndexStore(settings, _FakeEmbedder("fake-a", 4))
    a._indexes["fixed"] = SimpleNamespace(faiss=a._embed_all(rows))
    a._save("fixed")
    path = a._path("fixed")
    index = a._indexes["fixed"].faiss
    assert a._stale_reason(path, index, rows) is None
    assert "đổi model" in IndexStore(settings, _FakeEmbedder("fake-b", 4))._stale_reason(path, index, rows)
    assert "lệch DB" in a._stale_reason(path, index, rows[:1])
    other = [SimpleNamespace(id=i, document_id=1, text="x") for i in (3, 8)]
    assert "chunk_id" in a._stale_reason(path, index, other)
    path.with_name("meta.json").unlink()
    assert "meta.json" in a._stale_reason(path, index, rows)


def _hit(i, text="đoạn"):
    from app.schemas import ChunkHit

    return ChunkHit(chunk_id=i, text=text, document_id=1, document_title="T", source="s.pdf",
                    page=1, start_page=1, end_page=1, strategy="fixed", score=0.0)


def test_llm_respects_time_budget_and_falls_back(monkeypatch):
    import time

    from app.services.llm import AnswerGenerator

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("LLM_TIMEOUT_S", "0.5")  # ngân sách quá nhỏ → không gọi mạng, trả extractive ngay
    gen = AnswerGenerator(Settings())
    t0 = time.perf_counter()
    text, mode, cites, _ = gen.answer("hỏi", [_hit(1)])
    assert mode == "extractive" and cites and time.perf_counter() - t0 < 1


def test_retriever_rerank_mode_and_ready_filter():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.db import Base
    from app.models import Chunk, Document
    from app.services.retrieval import RerankUnavailable, Retriever

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add_all([
            Document(id=1, title="A", filename="a.pdf", stored_path="a", sha256="a", status="ready"),
            Document(id=2, title="B", filename="b.pdf", stored_path="b", sha256="b", status="processing"),
        ])
        texts = {1: "không liên quan", 2: "câu trả lời đúng", 3: "tài liệu đang xử lý"}
        for cid, t in texts.items():
            db.add(Chunk(id=cid, document_id=2 if cid == 3 else 1, strategy="fixed", ordinal=cid,
                         text=t, page=1, start_page=1, end_page=1, char_len=len(t)))
        db.commit()

        class Store:  # BM25 xếp chunk 3 (tài liệu chưa sẵn sàng) và chunk 1 lên đầu
            def search_bm25(self, *a):
                return [(3, 9.0), (1, 5.0), (2, 1.0)]

            def get(self, *a):
                return None

        class Rer:
            enabled = True

            def score(self, q, ts):
                return [1.0 if "đúng" in t else 0.0 for t in ts]

        s = Settings()
        r = Retriever(s, Store(), embedder=None, reranker=Rer())
        bm = r.search(db, "q", "fixed", "bm25", 2)
        assert [h.chunk_id for h in bm.hits] == [1, 2]  # bỏ chunk 3 nhưng vẫn đủ top-K
        rr = r.search(db, "q", "fixed", "rerank", 1)
        assert [h.chunk_id for h in rr.hits] == [2]  # cross-encoder đưa đoạn đúng lên đầu
        with pytest.raises(RerankUnavailable):
            Retriever(s, Store(), embedder=None, reranker=None).search(db, "q", "fixed", "rerank", 1)
