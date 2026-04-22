from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Mapping

from manifold_experiments.common.metrics_breakdown import (
    build_method_accuracy_summary as _build_method_accuracy_summary,
)

_GEMINI_BASELINE_METHOD = "gemini_baseline"
_LLM_AGENT_METHOD = "llm_agent"
_PERSISTENT_ADAPTER_METHOD = "persistent_adapter"


def _coerce_nonnegative_seconds(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed):
        return 0.0
    return max(0.0, parsed)


def _coerce_nonnegative_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _round_seconds(value: Any) -> float:
    return round(_coerce_nonnegative_seconds(value), 6)


def _default_timing_payload() -> Dict[str, Dict[str, float]]:
    return {
        _GEMINI_BASELINE_METHOD: {"inference_seconds": 0.0},
        _PERSISTENT_ADAPTER_METHOD: {
            "train_seconds": 0.0,
            "inference_seconds": 0.0,
        },
        _LLM_AGENT_METHOD: {
            "compactor_seconds": 0.0,
            "agent_seconds": 0.0,
            "total_seconds": 0.0,
        },
    }


def _default_token_payload() -> Dict[str, Dict[str, int]]:
    return {
        _GEMINI_BASELINE_METHOD: {"prompt_tokens": 0},
        _PERSISTENT_ADAPTER_METHOD: {
            "train_tokens": 0,
            "inference_tokens": 0,
        },
        _LLM_AGENT_METHOD: {
            "compactor_tokens": 0,
            "tool_tokens": 0,
            "total_tokens": 0,
        },
    }


def _nested_mapping(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    nested = payload.get(key)
    if isinstance(nested, Mapping):
        return nested
    return {}


@dataclass
class ExperimentResourceMetrics:
    timing: Dict[str, Dict[str, float]] = field(default_factory=_default_timing_payload)
    tokens: Dict[str, Dict[str, int]] = field(default_factory=_default_token_payload)

    def add_round_method(self, *, method_name: str, payload: Mapping[str, Any]) -> None:
        timing_seconds = payload.get("timing_seconds")
        if not isinstance(timing_seconds, Mapping):
            timing_seconds = {}

        token_usage = payload.get("token_usage")
        if not isinstance(token_usage, Mapping):
            token_usage = {}

        if method_name == _GEMINI_BASELINE_METHOD:
            self.timing[method_name]["inference_seconds"] += _coerce_nonnegative_seconds(
                timing_seconds.get("total")
            )
            self.tokens[method_name]["prompt_tokens"] += _coerce_nonnegative_int(
                token_usage.get("input_tokens")
            )
            return

        if method_name == _PERSISTENT_ADAPTER_METHOD:
            self.timing[method_name]["inference_seconds"] += _coerce_nonnegative_seconds(
                timing_seconds.get("total")
            )
            self.tokens[method_name]["inference_tokens"] += _coerce_nonnegative_int(
                token_usage.get("total_tokens")
            )
            return

        if method_name != _LLM_AGENT_METHOD:
            return

        self.timing[method_name]["compactor_seconds"] += _coerce_nonnegative_seconds(
            timing_seconds.get("compactor")
        )
        self.timing[method_name]["agent_seconds"] += _coerce_nonnegative_seconds(
            timing_seconds.get("tool_calls")
        )
        self.timing[method_name]["total_seconds"] += _coerce_nonnegative_seconds(
            timing_seconds.get("total")
        )
        self.tokens[method_name]["compactor_tokens"] += _coerce_nonnegative_int(
            token_usage.get("compactor_total_tokens")
        )
        self.tokens[method_name]["tool_tokens"] += _coerce_nonnegative_int(
            token_usage.get("tool_call_total_tokens")
        )
        self.tokens[method_name]["total_tokens"] += _coerce_nonnegative_int(
            token_usage.get("total_tokens")
        )

    def add_training_artifact(
        self,
        *,
        training_time_seconds: Any,
        training_token_usage: Any,
    ) -> None:
        self.timing[_PERSISTENT_ADAPTER_METHOD]["train_seconds"] += _coerce_nonnegative_seconds(
            training_time_seconds
        )

        if not isinstance(training_token_usage, Mapping):
            return

        total_tokens = _coerce_nonnegative_int(training_token_usage.get("total_tokens"))
        if total_tokens <= 0:
            total_tokens = _coerce_nonnegative_int(
                training_token_usage.get("input_tokens")
            ) + _coerce_nonnegative_int(training_token_usage.get("output_tokens"))
        self.tokens[_PERSISTENT_ADAPTER_METHOD]["train_tokens"] += total_tokens

    def merge_metrics(self, payload: Mapping[str, Any]) -> None:
        timing = payload.get("timing")
        if isinstance(timing, Mapping):
            gemini_timing = _nested_mapping(timing, _GEMINI_BASELINE_METHOD)
            self.timing[_GEMINI_BASELINE_METHOD]["inference_seconds"] += (
                _coerce_nonnegative_seconds(gemini_timing.get("inference_seconds"))
            )

            adapter_timing = _nested_mapping(timing, _PERSISTENT_ADAPTER_METHOD)
            self.timing[_PERSISTENT_ADAPTER_METHOD]["train_seconds"] += (
                _coerce_nonnegative_seconds(adapter_timing.get("train_seconds"))
            )
            self.timing[_PERSISTENT_ADAPTER_METHOD]["inference_seconds"] += (
                _coerce_nonnegative_seconds(adapter_timing.get("inference_seconds"))
            )

            agent_timing = _nested_mapping(timing, _LLM_AGENT_METHOD)
            self.timing[_LLM_AGENT_METHOD]["compactor_seconds"] += (
                _coerce_nonnegative_seconds(agent_timing.get("compactor_seconds"))
            )
            self.timing[_LLM_AGENT_METHOD]["agent_seconds"] += _coerce_nonnegative_seconds(
                agent_timing.get("agent_seconds")
            )
            self.timing[_LLM_AGENT_METHOD]["total_seconds"] += _coerce_nonnegative_seconds(
                agent_timing.get("total_seconds")
            )

        tokens = payload.get("tokens")
        if not isinstance(tokens, Mapping):
            return

        gemini_tokens = _nested_mapping(tokens, _GEMINI_BASELINE_METHOD)
        self.tokens[_GEMINI_BASELINE_METHOD]["prompt_tokens"] += _coerce_nonnegative_int(
            gemini_tokens.get("prompt_tokens")
        )

        adapter_tokens = _nested_mapping(tokens, _PERSISTENT_ADAPTER_METHOD)
        self.tokens[_PERSISTENT_ADAPTER_METHOD]["train_tokens"] += _coerce_nonnegative_int(
            adapter_tokens.get("train_tokens")
        )
        self.tokens[_PERSISTENT_ADAPTER_METHOD]["inference_tokens"] += (
            _coerce_nonnegative_int(adapter_tokens.get("inference_tokens"))
        )

        agent_tokens = _nested_mapping(tokens, _LLM_AGENT_METHOD)
        self.tokens[_LLM_AGENT_METHOD]["compactor_tokens"] += _coerce_nonnegative_int(
            agent_tokens.get("compactor_tokens")
        )
        self.tokens[_LLM_AGENT_METHOD]["tool_tokens"] += _coerce_nonnegative_int(
            agent_tokens.get("tool_tokens")
        )
        self.tokens[_LLM_AGENT_METHOD]["total_tokens"] += _coerce_nonnegative_int(
            agent_tokens.get("total_tokens")
        )

    def snapshot(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        adapter_train_seconds = self.timing[_PERSISTENT_ADAPTER_METHOD]["train_seconds"]
        adapter_inference_seconds = self.timing[_PERSISTENT_ADAPTER_METHOD]["inference_seconds"]
        agent_total_seconds = self.timing[_LLM_AGENT_METHOD]["total_seconds"]
        if agent_total_seconds <= 0.0:
            agent_total_seconds = (
                self.timing[_LLM_AGENT_METHOD]["compactor_seconds"]
                + self.timing[_LLM_AGENT_METHOD]["agent_seconds"]
            )

        adapter_train_tokens = self.tokens[_PERSISTENT_ADAPTER_METHOD]["train_tokens"]
        adapter_inference_tokens = self.tokens[_PERSISTENT_ADAPTER_METHOD]["inference_tokens"]
        agent_total_tokens = self.tokens[_LLM_AGENT_METHOD]["total_tokens"]
        if agent_total_tokens <= 0:
            agent_total_tokens = (
                self.tokens[_LLM_AGENT_METHOD]["compactor_tokens"]
                + self.tokens[_LLM_AGENT_METHOD]["tool_tokens"]
            )

        return {
            "timing": {
                _GEMINI_BASELINE_METHOD: {
                    "inference_seconds": _round_seconds(
                        self.timing[_GEMINI_BASELINE_METHOD]["inference_seconds"]
                    ),
                },
                _PERSISTENT_ADAPTER_METHOD: {
                    "train_seconds": _round_seconds(adapter_train_seconds),
                    "inference_seconds": _round_seconds(adapter_inference_seconds),
                    "total_seconds": _round_seconds(
                        adapter_train_seconds + adapter_inference_seconds
                    ),
                },
                _LLM_AGENT_METHOD: {
                    "compactor_seconds": _round_seconds(
                        self.timing[_LLM_AGENT_METHOD]["compactor_seconds"]
                    ),
                    "agent_seconds": _round_seconds(
                        self.timing[_LLM_AGENT_METHOD]["agent_seconds"]
                    ),
                    "total_seconds": _round_seconds(agent_total_seconds),
                },
            },
            "tokens": {
                _GEMINI_BASELINE_METHOD: {
                    "prompt_tokens": int(
                        self.tokens[_GEMINI_BASELINE_METHOD]["prompt_tokens"]
                    ),
                },
                _PERSISTENT_ADAPTER_METHOD: {
                    "train_tokens": int(adapter_train_tokens),
                    "inference_tokens": int(adapter_inference_tokens),
                    "total_tokens": int(adapter_train_tokens + adapter_inference_tokens),
                },
                _LLM_AGENT_METHOD: {
                    "compactor_tokens": int(
                        self.tokens[_LLM_AGENT_METHOD]["compactor_tokens"]
                    ),
                    "tool_tokens": int(self.tokens[_LLM_AGENT_METHOD]["tool_tokens"]),
                    "total_tokens": int(agent_total_tokens),
                },
            },
        }


def build_methods_with_resources(
    *,
    method_totals: Mapping[str, float],
    method_rounds: Mapping[str, int],
    method_invalid_choice_counts: Mapping[str, int] | None = None,
    resources: ExperimentResourceMetrics,
) -> Dict[str, Dict[str, Any]]:
    methods_payload = _build_method_accuracy_summary(
        method_totals=method_totals,
        method_rounds=method_rounds,
        method_invalid_choice_counts=method_invalid_choice_counts,
    )
    resource_snapshot = resources.snapshot()
    for method_name, payload in methods_payload.items():
        if method_name in resource_snapshot["timing"]:
            payload["timing"] = dict(resource_snapshot["timing"][method_name])
        if method_name in resource_snapshot["tokens"]:
            payload["tokens"] = dict(resource_snapshot["tokens"][method_name])
    return methods_payload


__all__ = [
    "ExperimentResourceMetrics",
    "build_methods_with_resources",
]
