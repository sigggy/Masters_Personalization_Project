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


def stream_comment_pages(
    client: ManifoldClient,
    *,
    user_id: str,
    page_size: int = 1000,
    page: int = 0,
    cutoff_ms: Optional[int] = None,
    max_pages: Optional[int] = None,
) -> Iterator[Dict[str, object]]:
    """Yield paginated comment payloads for a user with request metadata."""
    page = 0
    path = "/comments"

    while True:
        params: Dict[str, object] = {
            "limit": page_size,
            "userId": user_id,
            "page": page,
            "order": "newest",
        }

        endpoint = _format_endpoint(path, params)
        try:
            batch: List[Dict] = client.get_json(path, params=params)
        except Exception as exc:
            logger.warning("Failed to fetch comments page (page=%s): %s", page, exc)
            break

        if not isinstance(batch, list):
            logger.warning("Unexpected comments response type %s; stopping.", type(batch))
            break
        if not batch:
            break

        yield {
            "items": batch,
            "endpoint": endpoint,
            "page": page,
        }

        page += 1
        if max_pages is not None and page >= max_pages:
            break

        if cutoff_ms is not None:
            oldest_created = _created_ms(batch[-1].get("createdTime"))
            if oldest_created is not None and oldest_created < cutoff_ms:
                break
