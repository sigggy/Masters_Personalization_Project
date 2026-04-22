"""Shared helpers for ETL scripts that embed bets and comments via the internal API."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests

from manifold_common.models import (
    BetEmbeddingPayload,
    BetEmbeddingUpsertRequest,
    BetEmbeddingUpsertResponse,
    CommentEmbeddingPayload,
    CommentEmbeddingUpsertRequest,
    CommentEmbeddingUpsertResponse,
    PendingBet,
    PendingComment,
)

logger = logging.getLogger(__name__)

def normalize_optional_path(value: str | None) -> str | None:
    if not value:
        return None
    return str(Path(value).expanduser())


def resolve_verify(*, api_cert: str | None, disable_ssl_verify: bool) -> bool | str:
    if disable_ssl_verify:
        logger.warning("TLS verification disabled. This should only be used for testing.")
        return False
    if api_cert:
        path = Path(api_cert)
        if not path.exists():
            logger.warning("Certificate bundle %s does not exist; requests may fail.", path)
        return str(path)
    return True


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is required for embeddings API access.")
    return value


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class EmbeddingAPISettings:
    """Environment-backed settings for the internal embeddings API."""

    base_url: str
    api_key: str
    api_key_header: str
    timeout: int
    api_cert: str | None = None
    disable_ssl_verify: bool = False

    @classmethod
    def from_env(cls) -> "EmbeddingAPISettings":
        timeout_raw = os.getenv("INTERNAL_API_TIMEOUT", "30")
        try:
            timeout = int(timeout_raw)
        except ValueError as exc:
            raise ValueError("INTERNAL_API_TIMEOUT must be an integer.") from exc
        if timeout <= 0:
            raise ValueError("INTERNAL_API_TIMEOUT must be positive.")

        api_key_header = os.getenv("INTERNAL_API_KEY_HEADER", "X-API-Key").strip() or "X-API-Key"
        return cls(
            base_url=_require_env("INTERNAL_API_BASE_URL"),
            api_key=_require_env("INTERNAL_API_KEY"),
            api_key_header=api_key_header,
            timeout=timeout,
            api_cert=normalize_optional_path(os.getenv("INTERNAL_API_CERT_PATH")),
            disable_ssl_verify=_env_flag("INTERNAL_API_DISABLE_SSL_VERIFY", default=False),
        )

    @property
    def verify(self) -> bool | str:
        return resolve_verify(
            api_cert=self.api_cert,
            disable_ssl_verify=self.disable_ssl_verify,
        )


class EmbeddingsAPIClient:
    """Convenience wrapper around the internal embeddings API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        api_key_header: str,
        timeout: int,
        verify: bool | str,
    ) -> None:
        if not base_url:
            raise ValueError("API base URL is required.")
        if not api_key:
            raise ValueError("API key is required to call the embeddings API.")

        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({api_key_header: api_key})
        self._session.verify = verify

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "EmbeddingsAPIClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        url = f"{self._base_url}/{path.lstrip('/')}"
        response = self._session.request(method, url, timeout=self._timeout, **kwargs)
        response.raise_for_status()
        return response

    def get_pending_bets(self, *, limit: int) -> list[PendingBet]:
        response = self._request("GET", "/embeddings/bets/pending", params={"limit": limit})
        data = response.json()
        return [PendingBet.model_validate(item) for item in data]

    def get_pending_stage_bets(self, *, limit: int) -> list[PendingBet]:
        response = self._request(
            "GET",
            "/embeddings/stage/bets/pending",
            params={"limit": limit},
        )
        data = response.json()
        return [PendingBet.model_validate(item) for item in data]

    def get_pending_comments(self, *, limit: int) -> list[PendingComment]:
        response = self._request(
            "GET",
            "/embeddings/comments/pending",
            params={"limit": limit},
        )
        data = response.json()
        return [PendingComment.model_validate(item) for item in data]

    def get_pending_stage_comments(self, *, limit: int) -> list[PendingComment]:
        response = self._request(
            "GET",
            "/embeddings/stage/comments/pending",
            params={"limit": limit},
        )
        data = response.json()
        return [PendingComment.model_validate(item) for item in data]

    def upsert_bet_embeddings(
        self,
        payloads: Sequence[BetEmbeddingPayload],
    ) -> BetEmbeddingUpsertResponse:
        request = BetEmbeddingUpsertRequest(embeddings=list(payloads))
        response = self._request(
            "POST",
            "/embeddings/bets",
            json=request.model_dump(mode="json"),
        )
        return BetEmbeddingUpsertResponse.model_validate(response.json())

    def upsert_stage_bet_embeddings(
        self,
        payloads: Sequence[BetEmbeddingPayload],
    ) -> BetEmbeddingUpsertResponse:
        request = BetEmbeddingUpsertRequest(embeddings=list(payloads))
        response = self._request(
            "POST",
            "/embeddings/stage/bets",
            json=request.model_dump(mode="json"),
        )
        return BetEmbeddingUpsertResponse.model_validate(response.json())

    def upsert_comment_embeddings(
        self,
        payloads: Sequence[CommentEmbeddingPayload],
    ) -> CommentEmbeddingUpsertResponse:
        request = CommentEmbeddingUpsertRequest(embeddings=list(payloads))
        response = self._request(
            "POST",
            "/embeddings/comments",
            json=request.model_dump(mode="json"),
        )
        return CommentEmbeddingUpsertResponse.model_validate(response.json())

    def upsert_stage_comment_embeddings(
        self,
        payloads: Sequence[CommentEmbeddingPayload],
    ) -> CommentEmbeddingUpsertResponse:
        request = CommentEmbeddingUpsertRequest(embeddings=list(payloads))
        response = self._request(
            "POST",
            "/embeddings/stage/comments",
            json=request.model_dump(mode="json"),
        )
        return CommentEmbeddingUpsertResponse.model_validate(response.json())
