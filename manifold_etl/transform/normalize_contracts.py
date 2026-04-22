"""Transformation utilities for normalizing contract payloads."""

from __future__ import annotations

import logging
from datetime import datetime
from decimal import Decimal
from typing import List, Mapping, Sequence

from manifold_common.models import ContractClean as ContractCleanModel

logger = logging.getLogger(__name__)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return float(value)
    return value


def normalize_contracts(
    raw_items: Sequence[Mapping],
    *,
    collected_at: datetime,
) -> List[Mapping]:
    normalized: List[Mapping] = []
    for raw in raw_items:
        try:
            clean = ContractCleanModel.from_payload(
                dict(raw), collected_at=collected_at
            )
        except Exception as exc:
            logger.warning("Skipping invalid contract payload %s: %s", raw.get("id"), exc)
            continue
        normalized.append(clean.to_db_dict())
    return normalized


def prepare_raw_contracts(
    raw_items: Sequence[Mapping],
    *,
    fetched_at: datetime,
    endpoint: str,
) -> List[Mapping]:
    records: List[Mapping] = []
    for raw in raw_items:
        data = dict(raw)
        contract_id = data.get("id")
        if not contract_id:
            logger.warning("Skipping raw contract without id: %s", raw)
            continue
        payload = _json_safe(data)
        records.append(
            {
                "id": str(contract_id),
                "payload": payload,
                "fetched_at": fetched_at,
                "endpoint": endpoint,
            }
        )
    return records
