"""Shared embedding defaults used by the API and worker scripts."""

from __future__ import annotations

DEFAULT_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_MODEL_VERSION = "v1"
DEFAULT_BATCH_SIZE = 128
DEFAULT_UPSERT_BATCH_SIZE = 64

__all__ = [
    "DEFAULT_MODEL_NAME",
    "DEFAULT_MODEL_VERSION",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_UPSERT_BATCH_SIZE",
]
