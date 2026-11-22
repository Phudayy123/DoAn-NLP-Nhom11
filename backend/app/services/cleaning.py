"""Làm sạch văn bản trích xuất từ PDF."""
from __future__ import annotations

import re
import unicodedata

from .sections import is_heading

_HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-zà-ỹ])")
_SPACES = re.compile(r"[ \t ​]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_SENTENCE_END = re.compile(r"[.!?:;。]$")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(raw: str) -> str:
    """Chuẩn hoá một trang PDF.

    - NFC unicode, bỏ ký tự điều khiển
    - nối từ bị ngắt dòng bằng dấu gạch nối ("repre-\\nsentation")
    - gộp khoảng trắng dư thừa, dòng trống dư thừa
    - nối các dòng bị ngắt giữa câu (dòng trước không kết thúc câu, dòng sau viết thường)
    """
    if not raw:
        return ""
    text = unicodedata.normalize("NFC", raw).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1", text)
    text = _SPACES.sub(" ", text)
    lines = [ln.strip() for ln in text.split("\n")]

    merged: list[str] = []
    for ln in lines:
        if (
            merged
            and ln
            and merged[-1]
            and not _SENTENCE_END.search(merged[-1])
            and ln[0].islower()
            and not is_heading(merged[-1])
        ):
            merged[-1] = f"{merged[-1]} {ln}"
        else:
            merged.append(ln)

    text = "\n".join(merged)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()
