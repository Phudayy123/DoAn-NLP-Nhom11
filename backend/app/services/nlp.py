"""Tiền xử lý ngôn ngữ cho truy xuất từ khoá (BM25) với văn bản tiếng Việt / song ngữ.

Mỗi kỹ thuật là một cờ bật/tắt để đo (ablation) được đóng góp riêng của nó:

  norm     chuẩn hoá vị trí dấu thanh kiểu cũ → kiểu mới ("hoá"→"hóa", "thuý"→"thúy"),
           để cùng một từ không bị tách thành hai token khác nhau.
  fold     bỏ dấu ("tìm kiếm"→"tim kiem"), giúp khớp khi người dùng gõ không dấu
           hoặc khi PDF mất dấu; đổi lại, mất khả năng phân biệt các từ chỉ khác dấu.
  stop     loại stopword (từ chức năng như "và", "của", "the", "of"), giảm nhiễu do từ phổ biến.
  bigram   ngoài từng âm tiết còn thêm cặp âm tiết liền kề ("tích_vô", "vô_hướng"). Tiếng Việt viết
           theo âm tiết, từ ghép gồm 2–3 âm tiết nên bigram xấp xỉ khớp theo từ mà không cần bộ tách từ.
  segment  tách từ bằng thư viện pyvi hoặc underthesea nếu cài sẵn ("tìm_kiếm"); nếu không có
           thì bỏ qua và cảnh báo một lần.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

FLAGS = ("norm", "fold", "stop", "bigram", "segment")

# ------------------------------------------------------------------ stopwords
# Danh sách ngắn, chỉ gồm từ chức năng/từ để hỏi. Cố ý KHÔNG đưa "không" vào vì phủ định đổi nghĩa.
VI_STOPWORDS = frozenset(
    """và của là có được cho các một những này đó khi để trong với như thì mà bị cũng đã sẽ đang từ theo
    về tại vì nên hay hoặc nếu thế nào gì sao bao nhiêu ra lên vào rồi lại còn rất quá cả mỗi nhưng vậy
    đây kia ấy sau trước trên dưới giữa bằng do bởi làm ai đâu thật""".split()
)
EN_STOPWORDS = frozenset(
    "the a an of to in is are was were for and or on with by as at be it this that these those from".split()
)
STOPWORDS = VI_STOPWORDS | EN_STOPWORDS

# ------------------------------------------------------- chuẩn hoá dấu thanh
# Kiểu cũ: dấu đặt ở nguyên âm sau trong "oa/oe/uy" (hoà, khoẻ, thuý); kiểu mới: ở nguyên âm trước (hòa, khỏe, thúy)
_OLD_TO_NEW = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
}
_OA_OE_RE = re.compile("|".join(map(re.escape, _OLD_TO_NEW)))
_UY_MAP = {"ý": "úy", "ỳ": "ùy", "ỷ": "ủy", "ỹ": "ũy", "ỵ": "ụy"}
# "qu" là phụ âm đầu nên "quý", "quỳnh" giữ nguyên; chỉ đổi "uý" khi u là nguyên âm (thuý → thúy)
_UY_RE = re.compile("(?<!q)u([ýỳỷỹỵ])")


def normalize_tone_marks(text: str) -> str:
    text = _OA_OE_RE.sub(lambda m: _OLD_TO_NEW[m.group(0)], text)
    return _UY_RE.sub(lambda m: _UY_MAP[m.group(1)], text)


def fold_accents(text: str) -> str:
    """Bỏ dấu thanh và dấu mũ; đ → d."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if unicodedata.category(c) != "Mn"))


# ----------------------------------------------------------------- tách từ
_segmenter: Callable[[str], str] | None = None
_segmenter_checked = False


def _load_segmenter() -> Callable[[str], str] | None:
    global _segmenter, _segmenter_checked
    if _segmenter_checked:
        return _segmenter
    _segmenter_checked = True
    try:
        from pyvi import ViTokenizer  # type: ignore

        _segmenter = ViTokenizer.tokenize
    except Exception:  # noqa: BLE001
        try:
            from underthesea import word_tokenize  # type: ignore

            _segmenter = lambda t: word_tokenize(t, format="text")  # noqa: E731
        except Exception:  # noqa: BLE001
            log.warning("Cờ 'segment' được bật nhưng chưa cài pyvi/underthesea → bỏ qua tách từ")
    return _segmenter


# ------------------------------------------------------------------ cấu hình
@dataclass(frozen=True)
class TokenizerConfig:
    norm: bool = False
    fold: bool = False
    stop: bool = False
    bigram: bool = False
    segment: bool = False

    @classmethod
    def parse(cls, spec: str | None) -> "TokenizerConfig":
        flags = {x.strip().lower() for x in (spec or "").replace("+", ",").split(",") if x.strip()}
        flags.discard("base")
        unknown = flags - set(FLAGS)
        if unknown:
            raise ValueError(f"Cờ tokenizer không hợp lệ: {sorted(unknown)}; hợp lệ: {list(FLAGS)}")
        return cls(**{f: f in flags for f in FLAGS})

    def __str__(self) -> str:
        on = [f for f in FLAGS if getattr(self, f)]
        return "+".join(on) if on else "base"


Tokenizer = Callable[[str], list[str]]


def make_tokenizer(cfg: TokenizerConfig) -> Tokenizer:
    stop = frozenset(fold_accents(w) for w in STOPWORDS) if (cfg.stop and cfg.fold) else STOPWORDS

    def tokenize(text: str) -> list[str]:
        text = unicodedata.normalize("NFC", text).lower()
        if cfg.norm:
            text = normalize_tone_marks(text)
        if cfg.segment:
            seg = _load_segmenter()
            if seg is not None:
                text = seg(text)
        if cfg.fold:
            text = fold_accents(text)
        tokens = _TOKEN_RE.findall(text)
        if cfg.stop:
            tokens = [t for t in tokens if t not in stop]
        if cfg.bigram:
            tokens = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        return tokens

    return tokenize


# -------------------------------------------------- tokenizer mặc định toàn cục
_default_cfg = TokenizerConfig()
_default_tok: Tokenizer = make_tokenizer(_default_cfg)


def set_default_config(cfg: TokenizerConfig) -> None:
    """Gọi một lần lúc khởi động, trước khi dựng bất kỳ BM25Index nào."""
    global _default_cfg, _default_tok
    _default_cfg, _default_tok = cfg, make_tokenizer(cfg)


def get_default_config() -> TokenizerConfig:
    return _default_cfg


def get_default_tokenizer() -> Tokenizer:
    return _default_tok
