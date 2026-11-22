"""Đọc PDF theo từng trang để giữ metadata số trang."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .cleaning import clean_text


@dataclass
class PageText:
    page: int  # đánh số từ 1
    text: str


class PdfError(Exception):
    pass


def load_pdf_pages(path: Path) -> list[PageText]:
    from pypdf import PdfReader  # import muộn để test không cần pypdf
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise PdfError("PDF được mã hoá, không thể đọc") from exc
        pages: list[PageText] = []
        for i, page in enumerate(reader.pages, start=1):
            pages.append(PageText(page=i, text=clean_text(page.extract_text() or "")))
    except PdfError:
        raise
    except (PyPdfError, ValueError, OSError) as exc:
        raise PdfError(f"Không đọc được PDF: {exc}") from exc

    if not any(p.text.strip() for p in pages):
        raise PdfError("PDF không có text layer (có thể là bản scan). Cần OCR trước khi tải lên.")
    return pages
