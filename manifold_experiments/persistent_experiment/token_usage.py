from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

TOOL_CALL_TOTAL_TOKENS_FIELD = "tool_call_total_tokens"
COMPACTOR_TOTAL_TOKENS_FIELD = "compactor_total_tokens"
INPUT_TOKENS_FIELD = "input_tokens"
OUTPUT_TOKENS_FIELD = "output_tokens"
CALLS_FIELD = "calls"
ESTIMATED_CALLS_FIELD = "estimated_calls"
TOKEN_EST_CHARS_PER_TOKEN = 4
PERSISTENT_ADAPTER_METHOD_NAME = "persistent_adapter"


def _coerce_nonnegative_int(value: Any, *, default: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return max(0, int(default))
    return max(0, parsed)


def _estimate_text_tokens(value: Any) -> int:
    text = str(value or "")
    if not text:
        return 0
    safe_chars_per_token = max(1, int(TOKEN_EST_CHARS_PER_TOKEN))
    return max(1, len(text) // safe_chars_per_token)


def empty_token_usage_totals() -> Dict[str, int]:
    return {"total_tokens": 0}


def normalize_token_usage(
    raw_usage: Any,
    *,
    prompt: str,
    attempted_answers: Sequence[str],
    fallback_calls: int,
) -> Dict[str, Any]:
    calls = max(1, int(fallback_calls))

    if isinstance(raw_usage, Mapping):
        input_tokens = _coerce_nonnegative_int(raw_usage.get(INPUT_TOKENS_FIELD))
        output_tokens = _coerce_nonnegative_int(raw_usage.get(OUTPUT_TOKENS_FIELD))
        total_tokens = _coerce_nonnegative_int(raw_usage.get("total_tokens"))
        if total_tokens <= 0:
            if input_tokens > 0 or output_tokens > 0:
                total_tokens = input_tokens + output_tokens
        if total_tokens > 0:
            payload: Dict[str, Any] = {"total_tokens": int(total_tokens)}
            if input_tokens > 0:
                payload[INPUT_TOKENS_FIELD] = int(input_tokens)
            if output_tokens > 0:
                payload[OUTPUT_TOKENS_FIELD] = int(output_tokens)
            raw_calls = _coerce_nonnegative_int(raw_usage.get(CALLS_FIELD))
            if raw_calls > 0:
                payload[CALLS_FIELD] = int(raw_calls)
            estimated_calls = _coerce_nonnegative_int(raw_usage.get(ESTIMATED_CALLS_FIELD))
            if estimated_calls > 0:
                payload[ESTIMATED_CALLS_FIELD] = int(estimated_calls)
            if TOOL_CALL_TOTAL_TOKENS_FIELD in raw_usage:
                payload[TOOL_CALL_TOTAL_TOKENS_FIELD] = _coerce_nonnegative_int(
                    raw_usage.get(TOOL_CALL_TOTAL_TOKENS_FIELD)
                )
            if COMPACTOR_TOTAL_TOKENS_FIELD in raw_usage:
                payload[COMPACTOR_TOTAL_TOKENS_FIELD] = _coerce_nonnegative_int(
                    raw_usage.get(COMPACTOR_TOTAL_TOKENS_FIELD)
                )
            return payload

    input_tokens = _estimate_text_tokens(prompt) * calls
    output_tokens = sum(
        _estimate_text_tokens(answer)
        for answer in attempted_answers
    )
    return {
        INPUT_TOKENS_FIELD: int(input_tokens),
        OUTPUT_TOKENS_FIELD: int(output_tokens),
        "total_tokens": int(input_tokens + output_tokens),
        CALLS_FIELD: int(calls),
        ESTIMATED_CALLS_FIELD: int(calls),
    }


def add_token_usage_totals(target: Dict[str, int], usage: Mapping[str, Any]) -> None:
    summable_fields = (
        "total_tokens",
        INPUT_TOKENS_FIELD,
        OUTPUT_TOKENS_FIELD,
        CALLS_FIELD,
        ESTIMATED_CALLS_FIELD,
        TOOL_CALL_TOTAL_TOKENS_FIELD,
        COMPACTOR_TOTAL_TOKENS_FIELD,
    )
    for field in summable_fields:
        if field not in usage:
            continue
        target[field] = target.get(field, 0) + _coerce_nonnegative_int(usage.get(field))


def finalize_token_usage_totals(
    totals: Mapping[str, Any],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "total_tokens": _coerce_nonnegative_int(totals.get("total_tokens"))
    }
    optional_fields = (
        INPUT_TOKENS_FIELD,
        OUTPUT_TOKENS_FIELD,
        CALLS_FIELD,
        ESTIMATED_CALLS_FIELD,
        TOOL_CALL_TOTAL_TOKENS_FIELD,
        COMPACTOR_TOTAL_TOKENS_FIELD,
    )
    for field in optional_fields:
        if field not in totals:
            continue
        payload[field] = _coerce_nonnegative_int(totals.get(field))
    return payload


def aggregate_agent_trace_token_usage(
    *,
    trace: Mapping[str, Any],
    fallback_prompt: str,
    fallback_attempted_answers: Sequence[str],
    fallback_attempts: int,
    compactor_usage: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    totals: Dict[str, int] = {
        "total_tokens": 0,
        TOOL_CALL_TOTAL_TOKENS_FIELD: 0,
    }
    steps = trace.get("steps")
    if isinstance(steps, list) and steps:
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            step_prompt = str(step.get("prompt") or "")
            step_raw_response = str(step.get("raw_response") or "")
            step_usage = normalize_token_usage(
                step.get("token_usage"),
                prompt=step_prompt,
                attempted_answers=[step_raw_response],
                fallback_calls=1,
            )
            add_token_usage_totals(totals, step_usage)
            if str(step.get("action", "")).strip().lower() == "tool_call":
                totals[TOOL_CALL_TOTAL_TOKENS_FIELD] = totals.get(
                    TOOL_CALL_TOTAL_TOKENS_FIELD, 0
                ) + _coerce_nonnegative_int(step_usage.get("total_tokens"))

    if totals.get("total_tokens", 0) <= 0:
        fallback_usage = normalize_token_usage(
            None,
            prompt=fallback_prompt,
            attempted_answers=fallback_attempted_answers,
            fallback_calls=max(1, int(fallback_attempts)),
        )
        add_token_usage_totals(totals, fallback_usage)

    if isinstance(compactor_usage, Mapping):
        compactor_total = _coerce_nonnegative_int(compactor_usage.get("total_tokens"))
        if compactor_total > 0:
            totals["total_tokens"] = totals.get("total_tokens", 0) + int(compactor_total)
            totals[COMPACTOR_TOTAL_TOKENS_FIELD] = totals.get(
                COMPACTOR_TOTAL_TOKENS_FIELD, 0
            ) + int(compactor_total)

    return finalize_token_usage_totals(totals)


def normalize_logged_token_usage(payload: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, Mapping):
        return None
    if (
        "total_tokens" not in payload
        and "input_tokens" not in payload
        and "output_tokens" not in payload
    ):
        return None
    normalized = normalize_token_usage(
        payload,
        prompt="",
        attempted_answers=(),
        fallback_calls=1,
    )
    if TOOL_CALL_TOTAL_TOKENS_FIELD in payload:
        normalized[TOOL_CALL_TOTAL_TOKENS_FIELD] = _coerce_nonnegative_int(
            payload.get(TOOL_CALL_TOTAL_TOKENS_FIELD)
        )
    if COMPACTOR_TOTAL_TOKENS_FIELD in payload:
        normalized[COMPACTOR_TOTAL_TOKENS_FIELD] = _coerce_nonnegative_int(
            payload.get(COMPACTOR_TOTAL_TOKENS_FIELD)
        )
    return normalized


def empty_train_token_usage_totals() -> Dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
    }


def normalize_train_token_usage(payload: Any) -> Optional[Dict[str, int]]:
    if not isinstance(payload, Mapping):
        return None
    input_tokens = _coerce_nonnegative_int(payload.get("input_tokens"))
    output_tokens = _coerce_nonnegative_int(payload.get("output_tokens"))
    total_tokens = _coerce_nonnegative_int(payload.get("total_tokens"))
    calls = _coerce_nonnegative_int(payload.get("calls"))
    if total_tokens <= 0:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": int(total_tokens),
        "calls": int(calls),
    }


def add_train_token_usage_totals(target: Dict[str, int], usage: Mapping[str, Any]) -> None:
    target["input_tokens"] = target.get("input_tokens", 0) + _coerce_nonnegative_int(
        usage.get("input_tokens")
    )
    target["output_tokens"] = target.get("output_tokens", 0) + _coerce_nonnegative_int(
        usage.get("output_tokens")
    )
    target["total_tokens"] = target.get("total_tokens", 0) + _coerce_nonnegative_int(
        usage.get("total_tokens")
    )
    target["calls"] = target.get("calls", 0) + _coerce_nonnegative_int(usage.get("calls"))


def finalize_train_token_usage_totals(
    totals: Mapping[str, Any],
) -> Dict[str, int]:
    return {
        "input_tokens": _coerce_nonnegative_int(totals.get("input_tokens")),
        "output_tokens": _coerce_nonnegative_int(totals.get("output_tokens")),
        "total_tokens": _coerce_nonnegative_int(totals.get("total_tokens")),
        "calls": _coerce_nonnegative_int(totals.get("calls")),
    }


def checkpoint_meta_train_token_usage(checkpoint_meta: Any) -> Dict[str, int]:
    if not isinstance(checkpoint_meta, Mapping):
        return empty_train_token_usage_totals()
    usage = normalize_train_token_usage(checkpoint_meta.get("training_token_usage"))
    if usage is None:
        return empty_train_token_usage_totals()
    return usage


def build_method_train_token_usage(
    *,
    training_token_usage: Any,
    method_name: str = PERSISTENT_ADAPTER_METHOD_NAME,
) -> Dict[str, Dict[str, Any]]:
    normalized = normalize_logged_token_usage(training_token_usage)
    if normalized is None:
        return {}
    return {method_name: dict(normalized)}


def accumulate_method_token_usage_totals(
    *,
    target_totals: Dict[str, Dict[str, int]],
    source_method_token_usage: Mapping[str, Any],
) -> None:
    for method_name, payload in source_method_token_usage.items():
        normalized = normalize_logged_token_usage(payload)
        if normalized is None:
            continue
        method_totals = target_totals.setdefault(method_name, empty_token_usage_totals())
        add_token_usage_totals(method_totals, normalized)


def finalize_method_token_usage_totals(
    totals_by_method: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    return {
        method_name: finalize_token_usage_totals(method_totals)
        for method_name, method_totals in totals_by_method.items()
    }


__all__ = [
    "PERSISTENT_ADAPTER_METHOD_NAME",
    "add_train_token_usage_totals",
    "accumulate_method_token_usage_totals",
    "COMPACTOR_TOTAL_TOKENS_FIELD",
    "checkpoint_meta_train_token_usage",
    "TOOL_CALL_TOTAL_TOKENS_FIELD",
    "add_token_usage_totals",
    "aggregate_agent_trace_token_usage",
    "build_method_train_token_usage",
    "empty_train_token_usage_totals",
    "empty_token_usage_totals",
    "finalize_train_token_usage_totals",
    "finalize_method_token_usage_totals",
    "finalize_token_usage_totals",
    "normalize_train_token_usage",
    "normalize_logged_token_usage",
    "normalize_token_usage",
]
