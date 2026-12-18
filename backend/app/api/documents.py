from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Document
from ..schemas import DocumentOut
from ..services.ingest import ingest_document, purge_chunks

router = APIRouter(prefix="/documents", tags=["documents"])


def _get_or_404(db: Session, doc_id: int) -> Document:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(404, "Không tìm thấy tài liệu")
    return doc


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    title: str | None = Form(default=None, max_length=500),
    course: str | None = Form(default=None, max_length=300),
    author: str | None = Form(default=None, max_length=300),
    year: int | None = Form(default=None, ge=1900, le=2100),
    db: Session = Depends(get_db),
):
    s = get_settings()
    original = Path(file.filename or "document.pdf").name
    if not original.lower().endswith(".pdf"):
        raise HTTPException(415, "Chỉ hỗ trợ file PDF")

    limit = s.max_upload_mb * 1024 * 1024
    stored = s.upload_dir / f"{uuid.uuid4().hex}.pdf"
    sha = hashlib.sha256()
    size = 0
    try:
        with stored.open("wb") as out:
            first = True
            while chunk := await file.read(1024 * 1024):
                if first:
                    if not chunk.startswith(b"%PDF"):
                        raise HTTPException(415, "File không phải PDF hợp lệ")
                    first = False
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File vượt quá {s.max_upload_mb} MB")
                sha.update(chunk)
                out.write(chunk)
        if size == 0:
            raise HTTPException(400, "File rỗng")

        digest = sha.hexdigest()
        if db.scalar(select(Document.id).where(Document.sha256 == digest)):
            raise HTTPException(409, "Tài liệu này đã được tải lên")
    except BaseException:  # kể cả client ngắt kết nối giữa chừng: không để file mồ côi
        stored.unlink(missing_ok=True)
        raise

    doc = Document(
        title=(title or Path(original).stem)[:500],
        course=course,
        author=author,
        year=year,
        filename=original,
        stored_path=stored.relative_to(s.data_dir).as_posix(),  # tương đối: chạy được cả Windows lẫn Docker
        sha256=digest,
        status="processing",
    )
    db.add(doc)
    try:
        db.commit()
    except IntegrityError:  # hai lần upload cùng file gần như đồng thời: cả hai qua bước kiểm tra sha
        db.rollback()
        stored.unlink(missing_ok=True)
        raise HTTPException(409, "Tài liệu này đã được tải lên") from None
    db.refresh(doc)
    background.add_task(ingest_document, doc.id)
    return doc


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.scalars(select(Document).order_by(Document.created_at.desc())).all()


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: int, db: Session = Depends(get_db)):
    return _get_or_404(db, doc_id)


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = _get_or_404(db, doc_id)
    if doc.status == "processing":
        raise HTTPException(409, "Tài liệu đang được xử lý, thử lại sau")
    purge_chunks(db, doc.id)
    get_settings().resolve_upload(doc.stored_path).unlink(missing_ok=True)
    db.delete(doc)
    db.commit()


@router.post("/{doc_id}/reindex", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def reindex_document(doc_id: int, background: BackgroundTasks, db: Session = Depends(get_db)):
    doc = _get_or_404(db, doc_id)
    if doc.status == "processing":
        raise HTTPException(409, "Tài liệu đang được xử lý")
    doc.status, doc.error = "processing", None
    db.commit()
    background.add_task(ingest_document, doc.id)
    return doc
