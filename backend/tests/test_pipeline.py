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
    text, mode, cites, _, _ = gen.answer("hỏi", [_hit(1)])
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


# ------------------------------------------------- RRF có trọng số, trang bìa, bỏ trùng, cache query
from app.services.fusion import page_overlap, select_diverse  # noqa: E402


def test_rrf_weights():
    # w = 1, 1 giữ nguyên RRF gốc
    assert rrf_fuse([[1, 2], [2, 1]], k=60, weights=[1.0, 1.0]) == rrf_fuse([[1, 2], [2, 1]], k=60)
    # hạ trọng số nhánh đầu → chunk đứng đầu nhánh sau thắng
    assert rrf_fuse([[1, 2], [2, 1]], k=60, weights=[0.5, 1.0])[0][0] == 2
    with pytest.raises(ValueError):
        rrf_fuse([[1], [2]], weights=[1.0])


def test_page_overlap_and_select_diverse():
    assert page_overlap((1, 10, 13), (1, 8, 11)) == 0.5
    assert page_overlap((1, 27, 30), (1, 30, 33)) == 0.25
    assert page_overlap((1, 1, 4), (2, 1, 4)) == 0.0  # khác tài liệu
    spans = [(1, 27, 30), (1, 10, 13), (1, 8, 11), (2, 5, 6)]
    assert select_diverse(spans, 3, 0) == [0, 1, 2]  # tắt
    assert select_diverse(spans, 3, 0.5) == [0, 1, 3]  # bỏ (8–11) vì trùng (10–13)
    assert select_diverse(spans[:3], 3, 0.5) == [0, 1, 2]  # thiếu ứng viên → bù lại chunk bị bỏ


def test_cover_penalty_demotes_first_chunk():
    import dataclasses

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.db import Base
    from app.models import Chunk, Document
    from app.services.retrieval import Retriever

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(Document(id=1, title="A", filename="a.pdf", stored_path="a", sha256="a", status="ready"))
        for cid, ordinal, page in [(1, 0, 1), (2, 5, 20)]:
            db.add(Chunk(id=cid, document_id=1, strategy="fixed", ordinal=ordinal, text=f"t{cid}",
                         page=page, start_page=page, end_page=page, char_len=2))
        db.commit()

        class Store:  # chunk trang bìa (id 1) có điểm BM25 cao hơn một chút
            def search_bm25(self, *a):
                return [(1, 6.0), (2, 5.0)]

        off = Retriever(dataclasses.replace(Settings(), cover_penalty=1.0), Store(), embedder=None)
        assert [h.chunk_id for h in off.search(db, "q", "fixed", "bm25", 2).hits] == [1, 2]
        on = Retriever(dataclasses.replace(Settings(), cover_penalty=0.5), Store(), embedder=None)
        hits = on.search(db, "q", "fixed", "bm25", 2).hits
        assert [h.chunk_id for h in hits] == [2, 1]
        assert hits[1].score == 3.0 and hits[1].ordinal == 0


def test_embedder_query_cache(monkeypatch):
    import numpy as np

    from app.services.embedding import Embedder

    e = Embedder("dummy")
    calls = []

    def fake_encode(texts, batch_size=32):
        calls.append(texts)
        return np.ones((1, 4), dtype="float32")

    monkeypatch.setattr(e, "_encode", fake_encode)
    assert not e.ready
    v1 = e.encode_query("câu hỏi")
    v1[0, 0] = 99  # sửa bản trả về không làm hỏng cache
    v2 = e.encode_query("câu hỏi")
    assert len(calls) == 1 and v2[0, 0] == 1.0
    e.encode_query("câu khác")
    assert len(calls) == 2


def test_hybrid_document_filter_with_real_index(tmp_path):
    """Hybrid qua IndexStore thật (BM25 + FAISS): lọc document_ids áp dụng cho cả hai nhánh."""
    import dataclasses

    import numpy as np
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.db import Base
    from app.models import Chunk, Document
    from app.services.index_store import IndexStore
    from app.services.retrieval import Retriever

    class Emb:  # "mèo" → trục 0, còn lại → trục 1
        model_name, dim = "fake", 4

        def _vec(self, texts):
            v = np.zeros((len(texts), 4), dtype="float32")
            for i, t in enumerate(texts):
                v[i, 0 if "mèo" in t else 1] = 1.0
            return v

        def encode_passages(self, texts):
            return self._vec(texts)

        def encode_query(self, q):
            return self._vec([q])

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add_all([
            Document(id=1, title="A", filename="a.pdf", stored_path="a", sha256="a", status="ready"),
            Document(id=2, title="B", filename="b.pdf", stored_path="b", sha256="b", status="ready"),
        ])
        for cid, doc, text in [(1, 1, "con mèo đen"), (2, 2, "con mèo trắng"), (3, 2, "con chó")]:
            db.add(Chunk(id=cid, document_id=doc, strategy="fixed", ordinal=cid, text=text,
                         page=cid, start_page=cid, end_page=cid, char_len=len(text)))
        db.commit()

        s = dataclasses.replace(Settings(), data_dir=tmp_path, strategies=["fixed"])
        store = IndexStore(s, Emb())
        store.load_all(db)
        r = Retriever(s, store, Emb())
        everything = r.search(db, "mèo", "fixed", "hybrid", 3)
        assert {h.chunk_id for h in everything.hits[:2]} == {1, 2}
        only_b = r.search(db, "mèo", "fixed", "hybrid", 3, document_ids=[2])
        assert [h.chunk_id for h in only_b.hits] == [2, 3]  # chunk 1 (tài liệu A) bị loại ở cả hai nhánh
        assert only_b.hits[0].bm25_rank == 1 and only_b.hits[0].faiss_rank == 1


def test_context_and_citation_show_page_range():
    from app.services.llm import _citations, build_context, page_label

    assert page_label(27, 27) == "27" and page_label(27, 30) == "27–30"
    h = _hit(1)
    h.start_page, h.end_page = 27, 30
    assert "Trang: 27–30" in build_context([h])
    c = _citations([h], "đúng [1]", True)[0]
    assert (c.start_page, c.end_page) == (27, 30)


# ------------------------------------------------------- viết lại câu hỏi / hỏi tiếp
def test_parse_rewrite_formats():
    from app.services.query_rewrite import parse_rewrite

    q, k = parse_rewrite("CÂU HỎI: BLIP reranking có cứu được ảnh không?\nTỪ KHÓA: reranker, candidate pool, top-M.")
    assert q == "BLIP reranking có cứu được ảnh không?" and k == "reranker, candidate pool, top-M"
    q, k = parse_rewrite("**Câu hỏi:** \"X là gì?\"\n**Từ khóa:** a, b")
    assert q == "X là gì?" and k == "a, b"
    assert parse_rewrite("không đúng mẫu") == (None, None)


class _Gen:
    def __init__(self, text="CÂU HỎI: BLIP reranking có cứu được ảnh bị bỏ sót không?\nTỪ KHÓA: reranker, candidate pool",
                 enabled=True, fail=False):
        self.text, self.enabled, self.fail, self.calls = text, enabled, fail, 0

    def complete(self, system, user, budget_s, max_tokens=None, temperature=0.2):
        self.calls += 1
        if self.fail:
            raise RuntimeError("429")
        return self.text


def _rw_settings(**kw):
    import dataclasses

    return dataclasses.replace(Settings(), **kw)


def test_rewriter_plan_modes():
    from app.schemas import ChatTurn
    from app.services.query_rewrite import QueryRewriter

    # tắt viết lại, không lịch sử → không gọi LLM
    gen = _Gen()
    p = QueryRewriter(_rw_settings(query_rewrite=False), gen).plan("câu gốc")
    assert (p.bm25_query, p.semantic_query, gen.calls) == ("câu gốc", "câu gốc", 0)

    # bật viết lại, không lịch sử → BM25 thêm từ khoá, FAISS giữ câu gốc; lần 2 lấy cache
    gen = _Gen(text="CÂU HỎI: câu gốc\nTỪ KHÓA: reranker, candidate pool")
    rw = QueryRewriter(_rw_settings(query_rewrite=True), gen)
    p = rw.plan("câu gốc")
    assert p.bm25_query == "câu gốc reranker  candidate pool" and p.semantic_query == "câu gốc"
    assert p.rewritten is None and p.keywords == "reranker, candidate pool" and p.source == "llm"
    assert rw.plan("câu gốc").source == "cache" and gen.calls == 1

    # hỏi tiếp, tắt từ khoá → cả hai nhánh dùng câu tự đủ nghĩa, không thêm từ khoá
    hist = [ChatTurn(question="BLIP reranking hoạt động thế nào?", answer="Chấm lại Top-M ảnh.")]
    gen = _Gen()
    p = QueryRewriter(_rw_settings(query_rewrite=False), gen).plan("Nó có cứu được ảnh bị bỏ sót không?", hist)
    assert p.semantic_query == p.bm25_query == "BLIP reranking có cứu được ảnh bị bỏ sót không?"
    assert p.rewritten == p.semantic_query and p.keywords is None


def test_rewriter_fallback_without_llm():
    from app.schemas import ChatTurn
    from app.services.query_rewrite import QueryRewriter

    hist = [ChatTurn(question="BLIP reranking là gì?")]
    for gen in (_Gen(enabled=False), _Gen(fail=True)):
        p = QueryRewriter(_rw_settings(query_rewrite=True), gen).plan("nó chậm không?", hist)
        assert p.bm25_query == p.semantic_query == "BLIP reranking là gì? nó chậm không?"
        assert p.source == "fallback" and p.rewritten is None
    # history_turns = 0 → bỏ qua lịch sử
    p = QueryRewriter(_rw_settings(query_rewrite=False, history_turns=0), _Gen()).plan("nó?", hist)
    assert p.bm25_query == "nó?"


def test_answer_prompt_includes_history(monkeypatch):
    from app.schemas import ChatTurn
    from app.services.llm import AnswerGenerator

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    gen = AnswerGenerator(Settings())
    seen = {}

    def fake_complete(system, user, budget_s, max_tokens=None, temperature=0.2):
        seen["user"] = user
        return "Không [1]"

    monkeypatch.setattr(gen, "complete", fake_complete)
    text, mode, cites, _, _ = gen.answer(
        "Nó có cứu được không?", [_hit(1)],
        history=[ChatTurn(question="BLIP là gì?", answer="Mô hình ITM")], standalone="BLIP có cứu được không?",
    )
    assert mode == "llm" and cites
    assert "Hỏi: BLIP là gì?" in seen["user"] and "(Câu hỏi đầy đủ: BLIP có cứu được không?)" in seen["user"]


# ------------------------------------------------------------- gợi ý câu hỏi tiếp
def test_split_suggestions_formats():
    from app.services.llm import split_suggestions

    ans, sug = split_suggestions(
        "efSearch bằng 64 [1].\n\nGỢI Ý:\n- Tăng efSearch thì được gì?\n- M ảnh hưởng thế nào [2]?\n- Khác efConstruction ra sao"
    )
    assert ans == "efSearch bằng 64 [1]."
    assert sug == ["Tăng efSearch thì được gì?", "M ảnh hưởng thế nào?", "Khác efConstruction ra sao?"]
    # markdown, đánh số, câu hỏi nằm trên cùng dòng tiêu đề
    ans, sug = split_suggestions("Trả lời [1]\n\n**Gợi ý:**\n1. Câu một?\n2) Câu hai?\n3. Câu ba?\n4. Câu bốn?")
    assert ans == "Trả lời [1]" and sug == ["Câu một?", "Câu hai?", "Câu ba?"]
    assert split_suggestions("Không có phần gợi ý [1]") == ("Không có phần gợi ý [1]", [])


def test_answer_returns_suggestions_and_fallback(monkeypatch):
    from app.services.llm import NO_INFO, AnswerGenerator, fallback_suggestions

    h = _hit(1)
    h.section = "PHA C – Ảnh hưởng của tham số HNSW"
    assert fallback_suggestions([h], "efSearch là gì") == ["Giải thích thêm về Ảnh hưởng của tham số HNSW?"]

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    gen = AnswerGenerator(Settings())
    reply = {"text": "64 [1]\nGỢI Ý:\n- Tăng nó thì sao?"}
    monkeypatch.setattr(gen, "complete", lambda *a, **k: reply["text"])
    text, mode, cites, _, sug = gen.answer("efSearch?", [h])
    assert (text, mode, sug) == ("64 [1]", "llm", ["Tăng nó thì sao?"]) and cites
    reply["text"] = "64 [1]"  # LLM quên gợi ý → lấy từ tiêu đề slide
    assert gen.answer("efSearch?", [h])[4] == ["Giải thích thêm về Ảnh hưởng của tham số HNSW?"]
    reply["text"] = NO_INFO  # từ chối → không gợi ý, không trích dẫn
    assert gen.answer("thủ đô Pháp?", [h])[2:5:2] == ([], [])


# ------------------------------------------------------- rà soát vận hành
def test_request_rejects_blank_query_and_drops_empty_turns():
    from pydantic import ValidationError

    from app.schemas import SearchRequest

    with pytest.raises(ValidationError):
        SearchRequest(query="   ")
    r = SearchRequest(query="  efSearch?  ", history=[{"question": " "}, {"question": "HNSW là gì?"}])
    assert r.query == "efSearch?" and [t.question for t in r.history] == ["HNSW là gì?"]


def test_embedder_warmup_and_parallel_dedupe(monkeypatch):
    import threading
    import time as _t

    import numpy as np

    from app.services.embedding import Embedder

    e = Embedder("dummy")
    calls = []

    def slow_encode(texts, batch_size=32):
        calls.append(texts[0])
        _t.sleep(0.2)
        return np.ones((1, 4), dtype="float32")

    monkeypatch.setattr(e, "_encode", slow_encode)
    e._model = object()  # giả lập đã tải model
    assert not e.ready  # tải xong nhưng chưa làm nóng → giao diện vẫn chờ
    e.warmup()
    assert e.ready and len(calls) == 6
    calls.clear()
    threads = [threading.Thread(target=e.encode_query, args=("cùng một câu",)) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert calls == ["cùng một câu"]  # hai request song song chỉ chạy model một lần


def test_rewriter_locks_per_question():
    import threading
    import time as _t

    from app.schemas import ChatTurn
    from app.services.query_rewrite import QueryRewriter

    class SlowGen(_Gen):
        def complete(self, system, user, budget_s, max_tokens=None, temperature=0.2):
            self.calls += 1
            _t.sleep(0.4)
            return self.text

    gen = SlowGen()
    rw = QueryRewriter(_rw_settings(query_rewrite=False), gen)
    hist = [ChatTurn(question="BLIP reranking là gì?")]
    t0 = _t.perf_counter()
    ts = [threading.Thread(target=rw.plan, args=(q, hist)) for q in ("nó cứu được không?", "nó cứu được không?", "nó chậm không?")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    # 2 request cùng câu → 1 lần gọi; câu khác chạy song song, không phải chờ (≈0.4 s chứ không 0.8 s)
    assert gen.calls == 2 and _t.perf_counter() - t0 < 0.7


def test_split_suggestions_ignores_mid_answer_header():
    from app.services.llm import split_suggestions

    text = "Ý 1 [1].\nGợi ý triển khai: dùng cache.\n" + "\n".join(f"Ý {i} [1]." for i in range(2, 10))
    assert split_suggestions(text) == (text, [])
