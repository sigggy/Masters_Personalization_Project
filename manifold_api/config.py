"""Application configuration for the internal Manifold API."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Set

from dotenv import load_dotenv
from pydantic import BaseModel, Field

_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env")


class Settings(BaseModel):
    """Runtime configuration derived from environment variables."""

    api_keys: Set[str] = Field(default_factory=set)
    api_key_header: str = Field(default="X-API-Key")
    postgres_uri: str


def _parse_api_keys(raw: str | None) -> Set[str]:
    if not raw:
        return set()
    return {value.strip() for value in raw.split(",") if value.strip()}


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    api_keys = _parse_api_keys(os.getenv("API_KEYS"))
    header = os.getenv("API_KEY_HEADER", "X-API-Key")
    postgres_uri = os.getenv("POSTGRES_URI")
    if not postgres_uri:
        raise RuntimeError("POSTGRES_URI environment variable is required")
    return Settings(api_keys=api_keys, api_key_header=header, postgres_uri=postgres_uri)


__all__ = ["Settings", "get_settings"]
