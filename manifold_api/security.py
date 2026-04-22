"""Lightweight API key authentication utilities."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status

from .config import Settings, get_settings


async def require_api_key(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> str:
    """
    Validate that a caller supplied a configured API key.

    Returns the matching key on success to make downstream inspection possible.
    """
    if not settings.api_keys:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API keys are not configured.",
        )

    provided_key = request.headers.get(settings.api_key_header)
    if provided_key and provided_key in settings.api_keys:
        return provided_key

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key.",
        headers={"WWW-Authenticate": "API-Key"},
    )


__all__ = ["require_api_key"]
