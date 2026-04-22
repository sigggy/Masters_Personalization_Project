from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

PERSISTENT_ADAPTER_METHOD_NAME = "persistent_adapter"


def _coerce_nonnegative_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed):
        return 0.0
    return max(0.0, parsed)


def _round_seconds(value: Any) -> float:
    return round(_coerce_nonnegative_float(value), 6)


def empty_method_timing_totals() -> Dict[str, float]:
    return {"total": 0.0}


def normalize_logged_method_timing(payload: Any) -> Optional[Dict[str, float]]:
    if not isinstance(payload, Mapping):
        return None
    total = _coerce_nonnegative_float(payload.get("total"))
    normalized: Dict[str, float] = {"total": total}
    for key, value in payload.items():
        if not isinstance(key, str) or key == "total":
            continue
        normalized[key] = _coerce_nonnegative_float(value)
    return normalized


def add_method_timing_totals(
    target: Dict[str, float],
    timing: Mapping[str, Any],
) -> None:
    normalized = normalize_logged_method_timing(timing)
    if normalized is None:
        return
    for key, value in normalized.items():
        target[key] = target.get(key, 0.0) + _coerce_nonnegative_float(value)


def finalize_method_timing_totals(
    totals_by_method: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, float]]:
    return {
        method_name: {
            key: _round_seconds(value)
            for key, value in method_totals.items()
            if isinstance(key, str)
        }
        for method_name, method_totals in totals_by_method.items()
        if isinstance(method_name, str)
    }


def accumulate_method_timing_totals(
    *,
    target_totals: Dict[str, Dict[str, float]],
    source_method_timing: Mapping[str, Any],
) -> None:
    for method_name, payload in source_method_timing.items():
        if not isinstance(method_name, str):
            continue
        normalized = normalize_logged_method_timing(payload)
        if normalized is None:
            continue
        method_totals = target_totals.setdefault(method_name, empty_method_timing_totals())
        add_method_timing_totals(method_totals, normalized)


def build_method_train_timing(
    *,
    training_time_seconds: Any,
    method_name: str = PERSISTENT_ADAPTER_METHOD_NAME,
) -> Dict[str, Dict[str, float]]:
    return {method_name: {"total": _round_seconds(training_time_seconds)}}


__all__ = [
    "PERSISTENT_ADAPTER_METHOD_NAME",
    "accumulate_method_timing_totals",
    "add_method_timing_totals",
    "build_method_train_timing",
    "empty_method_timing_totals",
    "finalize_method_timing_totals",
    "normalize_logged_method_timing",
]
