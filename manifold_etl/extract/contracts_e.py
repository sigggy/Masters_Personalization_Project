from __future__ import annotations

import logging
from typing import Dict, Iterator, List, Optional
from urllib.parse import urlencode

from manifold_etl.manifold import ManifoldClient

logger = logging.getLogger(__name__)


def _created_ms(value) -> Optional[int]:
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _format_endpoint(path: str, params: Dict[str, object]) -> str:
    endpoint = f"GET /v0{path}"
    if not params:
        return endpoint
    return f"{endpoint}?{urlencode(params)}"


def stream_contract_pages(
    client: ManifoldClient,
    *,
    page_size: int = 1000,
    before: Optional[str] = None,
    cutoff_ms: Optional[int] = None,
    max_pages: Optional[int] = None,
) -> Iterator[Dict[str, object]]:
    """Yield paginated contract payloads with request metadata."""
    page = 0
    path = "/markets"

    while True:
        params: Dict[str, object] = {
            "limit": page_size,
            "sort": "created-time",
            "order": "desc",
        }
        if before:
            params["before"] = before

        endpoint = _format_endpoint(path, params)
        try:
            batch: List[Dict] = client.get_json(path, params=params)
        except Exception as exc:
            logger.warning("Failed to fetch contracts page (before=%s): %s", before, exc)
            break

        if not isinstance(batch, list):
            logger.warning("Unexpected contracts response type %s; stopping.", type(batch))
            break
        if not batch:
            break

        yield {
            "items": batch,
            "endpoint": endpoint,
            "before": before,
        }

        before = batch[-1].get("id")
        if not before:
            logger.warning("Stopping pagination early: last contract is missing an id")
            break

        page += 1
        if max_pages is not None and page >= max_pages:
            break

        if cutoff_ms is not None:
            oldest_created = _created_ms(batch[-1].get("createdTime"))
            if oldest_created is not None and oldest_created < cutoff_ms:
                break
