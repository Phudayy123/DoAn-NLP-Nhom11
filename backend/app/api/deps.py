from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, status

from ..config import get_settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Nếu APP_API_KEY được đặt thì bắt buộc header X-API-Key."""
    expected = get_settings().app_api_key
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "API key không hợp lệ")
