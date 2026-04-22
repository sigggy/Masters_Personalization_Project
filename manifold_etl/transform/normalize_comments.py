"""Transformation utilities for normalizing comment payloads."""

from __future__ import annotations

import logging
from datetime import datetime
from decimal import Decimal
from typing import List, Mapping, Sequence

from manifold_common.models import CommentClean as CommentCleanModel

logger = logging.getLogger(__name__)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return float(value)
    return value


def normalize_comments(
    raw_items: Sequence[Mapping],
    *,
    collected_at: datetime,
) -> List[Mapping]:
    normalized: List[Mapping] = []
    for raw in raw_items:
        try:
            clean = CommentCleanModel.from_payload(dict(raw), collected_at=collected_at)
        except Exception as exc:
            logger.warning("Skipping invalid comment payload %s: %s", raw.get("id"), exc)
            continue
        normalized.append(clean.to_db_dict())
    return normalized


def prepare_raw_comments(
    raw_items: Sequence[Mapping],
    *,
    fetched_at: datetime,
    endpoint: str,
) -> List[Mapping]:
    records: List[Mapping] = []
    for raw in raw_items:
        data = dict(raw)
        comment_id = data.get("id")
        if not comment_id:
            logger.warning("Skipping raw comment without id: %s", raw)
            continue
        payload = _json_safe(data)
        records.append(
            {
                "id": str(comment_id),
                "payload": payload,
                "fetched_at": fetched_at,
                "endpoint": endpoint,
            }
        )
    return records
