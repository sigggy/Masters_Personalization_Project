from __future__ import annotations

import logging
from typing import Dict, Iterator, List, Optional

from manifold_etl.manifold import ManifoldClient

logger = logging.getLogger(__name__)

def stream_users(
    client: ManifoldClient,
    *,
    page_size: int = 1000,
    before: Optional[str] = None,
    max_pages: Optional[int] = None,
) -> Iterator[Dict]:
    """Yield users from the API, handling pagination."""
    page = 0
    while True:
        params: Dict[str, object] = {"limit": page_size}
        if before:
            params["before"] = before

        batch: List[Dict] = client.get_json("/users", params=params)
        if not batch:
            break

        for user in batch:
            yield user

        before = batch[-1].get("id")
        if not before:
            logger.warning("Stopping pagination early: last user is missing an id")
            break
        page += 1

        if max_pages is not None and page >= max_pages:
            break
