from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env")


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is required for Agent Tool API.")
    return value


def _parse_api_keys(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(value.strip() for value in raw.split(",") if value.strip())


class AgentApiConfig(BaseModel):
    """Single source of truth for agent tool API configuration."""

    model_config = ConfigDict(frozen=True)

    postgres_uri: str = Field(default_factory=lambda: _require_env("POSTGRES_URI"))
    api_keys: frozenset[str] = Field(
        default_factory=lambda: _parse_api_keys(os.getenv("AGENT_TOOL_API_KEYS"))
    )
    api_key_header: str = Field(
        default_factory=lambda: os.getenv("AGENT_TOOL_API_KEY_HEADER", "X-API-Key").strip()
        or "X-API-Key"
    )

    # Concurrency/backpressure
    max_concurrent_requests: int = 8
    queue_timeout_s: float = 2.0

    # DB pool
    pool_size: int = 8
    max_overflow: int = 0
    pool_timeout_s: int = 5

    # Query timeouts
    statement_timeout_ms: int = 8000
    query_timeout_s: float = 10.0

    # Limits
    max_window_days: int = 365
    max_lookback_days: int = 365
    max_limit: int = 15
    max_top_k: int = 15
    sample_limit: int = 7

    # Embeddings
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_model_version: str = "v1"
    embedding_device: Optional[str] = None
    embedding_max_seq_length: int = 512
