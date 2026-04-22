from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

_METHODS_WITH_RESOURCE_BREAKDOWN: Tuple[str, ...] = (
    "gemini_baseline",
    "persistent_adapter",
    "llm_agent",
)
_METHODS_WITH_ACCURACY: Tuple[str, ...] = (
    "random_baseline",
    "gemini_baseline",
    "persistent_adapter",
    "llm_agent",
)
_METHOD_OUTPUT_ORDER: Tuple[str, ...] = (
    *_METHODS_WITH_ACCURACY,
)


def _coerce_nonnegative_seconds(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if parsed < 0:
        return 0.0
    return float(parsed)


def _coerce_nonnegative_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _coerce_optional_accuracy(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _method_timing_value(
    payloads: Mapping[str, Any],
    method_name: str,
    key: str,
) -> float:
    method_payload = payloads.get(method_name)
    if not isinstance(method_payload, Mapping):
        return 0.0
    return _coerce_nonnegative_seconds(method_payload.get(key))


def _method_token_value(
    payloads: Mapping[str, Any],
    method_name: str,
    key: str,
) -> int:
    method_payload = payloads.get(method_name)
    if not isinstance(method_payload, Mapping):
        return 0
    return _coerce_nonnegative_int(method_payload.get(key))


def _round_metric(value: float) -> float:
    return round(_coerce_nonnegative_seconds(value), 6)


def build_method_timing_breakdown(
    *,
    inference_timing: Mapping[str, Any],
    train_timing: Mapping[str, Any],
) -> Dict[str, Dict[str, float]]:
    gemini_inference_seconds = _method_timing_value(
        inference_timing,
        "gemini_baseline",
        "total",
    )

    adapter_train_seconds = _method_timing_value(
        train_timing,
        "persistent_adapter",
        "total",
    )
    adapter_inference_seconds = _method_timing_value(
        inference_timing,
        "persistent_adapter",
        "total",
    )
    adapter_total_seconds = adapter_train_seconds + adapter_inference_seconds

    agent_total_seconds = _method_timing_value(
        inference_timing,
        "llm_agent",
        "total",
    )
    agent_compactor_seconds = _method_timing_value(
        inference_timing,
        "llm_agent",
        "compactor",
    )
    agent_seconds = _method_timing_value(
        inference_timing,
        "llm_agent",
        "tool_calls",
    )

    return {
        "gemini_baseline": {
            "inference_seconds": _round_metric(gemini_inference_seconds),
        },
        "persistent_adapter": {
            "train_seconds": _round_metric(adapter_train_seconds),
            "inference_seconds": _round_metric(adapter_inference_seconds),
            "total_seconds": _round_metric(adapter_total_seconds),
        },
        "llm_agent": {
            "compactor_seconds": _round_metric(agent_compactor_seconds),
            "agent_seconds": _round_metric(agent_seconds),
            "total_seconds": _round_metric(agent_total_seconds),
        },
    }


def build_method_token_breakdown(
    *,
    inference_tokens: Mapping[str, Any],
    train_tokens: Mapping[str, Any],
) -> Dict[str, Dict[str, int]]:
    gemini_prompt_tokens = _method_token_value(
        inference_tokens,
        "gemini_baseline",
        "input_tokens",
    )

    adapter_train_tokens = _method_token_value(
        train_tokens,
        "persistent_adapter",
        "total_tokens",
    )
    adapter_inference_tokens = _method_token_value(
        inference_tokens,
        "persistent_adapter",
        "total_tokens",
    )
    adapter_total_tokens = adapter_train_tokens + adapter_inference_tokens

    agent_total_tokens = _method_token_value(
        inference_tokens,
        "llm_agent",
        "total_tokens",
    )
    agent_compactor_tokens = _method_token_value(
        inference_tokens,
        "llm_agent",
        "compactor_total_tokens",
    )
    agent_tool_tokens = _method_token_value(
        inference_tokens,
        "llm_agent",
        "tool_call_total_tokens",
    )
    return {
        "gemini_baseline": {
            "prompt_tokens": int(gemini_prompt_tokens),
        },
        "persistent_adapter": {
            "train_tokens": int(adapter_train_tokens),
            "inference_tokens": int(adapter_inference_tokens),
            "total_tokens": int(adapter_total_tokens),
        },
        "llm_agent": {
            "compactor_tokens": int(agent_compactor_tokens),
            "tool_tokens": int(agent_tool_tokens),
            "total_tokens": int(agent_total_tokens),
        },
    }


def build_per_user_scores(metrics: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    methods = metrics.get("methods")
    if not isinstance(methods, Mapping):
        methods = {}
    return {
        method_name: _coerce_optional_accuracy(
            methods.get(method_name, {}).get("accuracy")
            if isinstance(methods.get(method_name), Mapping)
            else None
        )
        for method_name in _METHODS_WITH_ACCURACY
    }


def _ordered_method_names(
    method_totals: Mapping[str, float],
    method_rounds: Mapping[str, int],
) -> List[str]:
    names = set(_METHODS_WITH_ACCURACY)
    names.update(
        name
        for name in method_totals.keys()
        if isinstance(name, str) and name in _METHODS_WITH_ACCURACY
    )
    names.update(
        name
        for name in method_rounds.keys()
        if isinstance(name, str) and name in _METHODS_WITH_ACCURACY
    )

    ordered = [name for name in _METHOD_OUTPUT_ORDER if name in names]
    for name in sorted(names):
        if name not in ordered:
            ordered.append(name)
    return ordered


def build_method_accuracy_summary(
    *,
    method_totals: Mapping[str, float],
    method_rounds: Mapping[str, int],
    method_invalid_choice_counts: Mapping[str, int] | None = None,
) -> Dict[str, Dict[str, Any]]:
    methods_payload: Dict[str, Dict[str, Any]] = {}
    include_invalid_choice_counts = method_invalid_choice_counts is not None
    invalid_choice_counts = method_invalid_choice_counts or {}

    for method_name in _ordered_method_names(method_totals, method_rounds):
        total_correct = float(method_totals.get(method_name, 0.0))
        rounds = int(method_rounds.get(method_name, 0))
        payload: Dict[str, Any] = {
            "total_correct": total_correct,
            "rounds": rounds,
            "accuracy": (total_correct / rounds) if rounds else None,
        }
        if include_invalid_choice_counts:
            payload["invalid_choice_count"] = int(invalid_choice_counts.get(method_name, 0))
        methods_payload[method_name] = payload

    return methods_payload


def build_methods_with_resources(
    *,
    method_totals: Mapping[str, float],
    method_rounds: Mapping[str, int],
    timing_breakdown: Mapping[str, Mapping[str, Any]],
    token_breakdown: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    methods_payload = build_method_accuracy_summary(
        method_totals=method_totals,
        method_rounds=method_rounds,
    )
    for method_name, payload in methods_payload.items():
        if method_name in timing_breakdown:
            payload["timing"] = dict(timing_breakdown[method_name])
        if method_name in token_breakdown:
            payload["tokens"] = dict(token_breakdown[method_name])
    return methods_payload


__all__ = [
    "build_method_timing_breakdown",
    "build_method_token_breakdown",
    "build_method_accuracy_summary",
    "build_methods_with_resources",
    "build_per_user_scores",
]
