"""Persistent-experiment graphing for timing/token/accuracy breakdowns."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..data_helpers import read_jsonl, write_csv

METHOD_ORDER: Tuple[str, ...] = (
    "gemini_baseline",
    "persistent_adapter",
    "llm_agent",
)
ACCURACY_METHOD_ORDER: Tuple[str, ...] = (
    "random_baseline",
    *METHOD_ORDER,
)
METHOD_LABELS: Dict[str, str] = {
    "random_baseline": "Random Sampling Baseline (RCB)",
    "gemini_baseline": "LLM Prompting Baseline (LPB)",
    "persistent_adapter": "Per-User LoRA (PUL)",
    "llm_agent": "Agent-Based Method (ABM)",
}
METHOD_TICK_LABELS: Dict[str, str] = {
    "random_baseline": "Random Sampling\nBaseline (RCB)",
    "gemini_baseline": "LLM Prompting\nBaseline (LPB)",
    "persistent_adapter": "Per-User LoRA\n(PUL)",
    "llm_agent": "Agent-Based\nMethod (ABM)",
}
METHOD_COLORS: Dict[str, str] = {
    "random_baseline": "#9C755F",
    "gemini_baseline": "#4E79A7",
    "persistent_adapter": "#59A14F",
    "llm_agent": "#E15759",
}

TIMING_SEGMENTS: Dict[str, Sequence[Tuple[str, str, str]]] = {
    "gemini_baseline": (
        ("inference_seconds", "LPB inference", "#4E79A7"),
    ),
    "persistent_adapter": (
        ("train_seconds", "Per-User LoRA (PUL) train", "#59A14F"),
        ("inference_seconds", "Per-User LoRA (PUL) inference", "#76B7B2"),
    ),
    "llm_agent": (
        ("compactor_seconds", "ABM compactor", "#E15759"),
        ("agent_seconds", "ABM tool cycles", "#F28E2B"),
        ("other_seconds", "ABM leftover", "#B07AA1"),
    ),
}
TOKEN_SEGMENTS: Dict[str, Sequence[Tuple[str, str, str]]] = {
    "gemini_baseline": (
        ("prompt_tokens", "LPB prompt", "#4E79A7"),
    ),
    "persistent_adapter": (
        ("train_tokens", "Per-User LoRA (PUL) train", "#59A14F"),
        ("inference_tokens", "Per-User LoRA (PUL) inference", "#76B7B2"),
    ),
    "llm_agent": (
        ("compactor_tokens", "ABM compactor", "#E15759"),
        ("tool_tokens", "ABM tool calls", "#F28E2B"),
        ("other_tokens", "ABM leftover", "#B07AA1"),
    ),
}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, parsed)


def _as_user_label(value: Any) -> str:
    text = str(value) if value is not None else ""
    text = text.strip()
    if not text:
        return "unknown"
    return text[:10]


def _augment_timing_payload(method: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
    augmented = dict(payload)
    if method != "llm_agent":
        return augmented

    total = _as_float(payload.get("total_seconds"))
    visible = _as_float(payload.get("compactor_seconds")) + _as_float(
        payload.get("agent_seconds")
    )
    other = max(0.0, total - visible)
    if other > 0.0:
        augmented["other_seconds"] = other
    return augmented


def _augment_token_payload(method: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
    augmented = dict(payload)
    if method != "llm_agent":
        return augmented

    total = _as_float(payload.get("total_tokens"))
    visible = _as_float(payload.get("compactor_tokens")) + _as_float(
        payload.get("tool_tokens")
    )
    other = max(0.0, total - visible)
    if other > 0.0:
        augmented["other_tokens"] = other
    return augmented


def _augment_breakdown_payload(
    method: str,
    *,
    value_key: str,
    payload: Mapping[str, Any],
) -> Dict[str, Any]:
    if value_key == "timing":
        return _augment_timing_payload(method, payload)
    if value_key == "tokens":
        return _augment_token_payload(method, payload)
    return dict(payload)


def _augment_nested_breakdown_payloads(
    nested_payloads: Mapping[str, Any],
    *,
    value_key: str,
) -> Dict[str, Dict[str, Any]]:
    augmented: Dict[str, Dict[str, Any]] = {}
    for method, method_payload in nested_payloads.items():
        if not isinstance(method, str):
            continue
        augmented[method] = _augment_breakdown_payload(
            method,
            value_key=value_key,
            payload=_as_mapping(method_payload),
        )
    return augmented


def _extract_total_rows(metrics_payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    methods = _as_mapping(metrics_payload.get("methods"))
    rows: List[Dict[str, Any]] = []
    for method in METHOD_ORDER:
        payload = _as_mapping(methods.get(method))
        rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "accuracy": _as_float(payload.get("accuracy")),
                "timing": _augment_breakdown_payload(
                    method,
                    value_key="timing",
                    payload=_as_mapping(payload.get("timing")),
                ),
                "tokens": _augment_breakdown_payload(
                    method,
                    value_key="tokens",
                    payload=_as_mapping(payload.get("tokens")),
                ),
            }
        )
    return rows


def _extract_per_user_rows(metrics_payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    per_user = metrics_payload.get("per_user_accuracy")
    if not isinstance(per_user, list):
        return []

    rows: List[Dict[str, Any]] = []
    for row in per_user:
        if not isinstance(row, Mapping):
            continue
        rows.append(
            {
                "user_id": str(row.get("user_id", "")),
                "scores": dict(_as_mapping(row.get("scores"))),
                "timing": _augment_nested_breakdown_payloads(
                    _as_mapping(row.get("timing")),
                    value_key="timing",
                ),
                "tokens": _augment_nested_breakdown_payloads(
                    _as_mapping(row.get("tokens")),
                    value_key="tokens",
                ),
            }
        )
    return rows


def _timing_total_for_method(method: str, payload: Mapping[str, Any]) -> float:
    if method == "gemini_baseline":
        return _as_float(payload.get("inference_seconds"))
    if method == "persistent_adapter":
        total = _as_float(payload.get("total_seconds"))
        if total > 0.0:
            return total
        return _as_float(payload.get("train_seconds")) + _as_float(
            payload.get("inference_seconds")
        )
    if method == "llm_agent":
        total = _as_float(payload.get("total_seconds"))
        if total > 0.0:
            return total
        agent_seconds = _as_float(payload.get("agent_seconds"))
        if agent_seconds <= 0.0:
            # Backward compatibility for older metrics payloads.
            agent_seconds = _as_float(payload.get("tool_call_seconds"))
        return (
            _as_float(payload.get("compactor_seconds"))
            + agent_seconds
        )
    return 0.0


def _token_total_for_method(method: str, payload: Mapping[str, Any]) -> float:
    if method == "gemini_baseline":
        return _as_float(payload.get("prompt_tokens"))
    if method == "persistent_adapter":
        total = _as_float(payload.get("total_tokens"))
        if total > 0.0:
            return total
        return _as_float(payload.get("train_tokens")) + _as_float(
            payload.get("inference_tokens")
        )
    if method == "llm_agent":
        total = _as_float(payload.get("total_tokens"))
        if total > 0.0:
            return total
        # Backward compatibility for older payloads that included leftover_tokens.
        leftover_tokens = _as_float(payload.get("leftover_tokens"))
        return (
            _as_float(payload.get("compactor_tokens"))
            + _as_float(payload.get("tool_tokens"))
            + leftover_tokens
        )
    return 0.0


def _build_total_accuracy_rows(total_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in total_rows:
        method = str(row.get("method"))
        rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "accuracy": _as_float(row.get("accuracy")),
            }
        )
    return rows


def _build_total_breakdown_rows(
    *,
    total_rows: Sequence[Mapping[str, Any]],
    value_key: str,
    segment_map: Mapping[str, Sequence[Tuple[str, str, str]]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in total_rows:
        method = str(row.get("method"))
        method_payload = _as_mapping(row.get(value_key))
        for field, label, _ in segment_map.get(method, ()):
            rows.append(
                {
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "segment": label,
                    "field": field,
                    "value": _as_float(method_payload.get(field)),
                }
            )
    return rows


def _build_per_user_accuracy_rows(per_user_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user_row in per_user_rows:
        user_id = str(user_row.get("user_id", ""))
        scores = _as_mapping(user_row.get("scores"))
        for method in ACCURACY_METHOD_ORDER:
            score_value = scores.get(method)
            if score_value is None:
                continue
            rows.append(
                {
                    "user_id": user_id,
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "accuracy": _as_float(score_value),
                }
            )
    return rows


def _build_per_user_breakdown_rows(
    *,
    per_user_rows: Sequence[Mapping[str, Any]],
    value_key: str,
    segment_map: Mapping[str, Sequence[Tuple[str, str, str]]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user_row in per_user_rows:
        user_id = str(user_row.get("user_id", ""))
        method_breakdown = _as_mapping(user_row.get(value_key))
        for method in METHOD_ORDER:
            method_payload = _as_mapping(method_breakdown.get(method))
            for field, label, _ in segment_map.get(method, ()):
                rows.append(
                    {
                        "user_id": user_id,
                        "method": method,
                        "method_label": METHOD_LABELS.get(method, method),
                        "segment": label,
                        "field": field,
                        "value": _as_float(method_payload.get(field)),
                    }
                )
    return rows


def _plot_total_accuracy(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping persistent total accuracy graph.")
        return

    labels = [
        METHOD_TICK_LABELS.get(
            str(row.get("method")),
            str(row.get("method_label", "")),
        )
        for row in rows
    ]
    values = [_as_float(row.get("accuracy")) for row in rows]
    colors = [METHOD_COLORS.get(str(row.get("method")), "#4E79A7") for row in rows]

    plt.figure(figsize=(9.5, 5.5))
    bars = plt.bar(labels, values, color=colors, width=0.6)
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.01,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.ylim(0.0, max(1.0, max(values, default=0.0) * 1.15))
    plt.ylabel("Accuracy")
    plt.title("Total Accuracy By Method")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _plot_total_stacked(
    path: Path,
    *,
    total_rows: Sequence[Mapping[str, Any]],
    value_key: str,
    segment_map: Mapping[str, Sequence[Tuple[str, str, str]]],
    y_label: str,
    title: str,
) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print(f"matplotlib not installed; skipping '{title}' graph.")
        return

    labels = [METHOD_LABELS.get(str(row.get("method")), str(row.get("method"))) for row in total_rows]
    used_labels: set[str] = set()

    plt.figure(figsize=(9, 5))
    max_total = 0.0
    for idx, row in enumerate(total_rows):
        method = str(row.get("method"))
        method_payload = _as_mapping(row.get(value_key))
        bottom = 0.0
        for field, segment_label, color in segment_map.get(method, ()):
            value = _as_float(method_payload.get(field))
            if value <= 0.0:
                continue
            label = segment_label if segment_label not in used_labels else None
            plt.bar(
                idx,
                value,
                bottom=bottom,
                width=0.62,
                color=color,
                label=label,
            )
            if label is not None:
                used_labels.add(segment_label)
            bottom += value
        max_total = max(max_total, bottom)
        if bottom > 0:
            plt.text(idx, bottom, f"{bottom:.1f}", ha="center", va="bottom", fontsize=9)

    plt.xticks(list(range(len(labels))), labels)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    if used_labels:
        plt.legend(loc="upper right", fontsize=8)
    plt.ylim(0.0, max(1.0, max_total * 1.2))
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _plot_per_user_accuracy(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping persistent per-user accuracy graph.")
        return

    user_ids = sorted({str(row.get("user_id", "")) for row in rows})
    if not user_ids:
        print("No per-user rows available; skipping persistent per-user accuracy graph.")
        return
    user_index = {user_id: idx for idx, user_id in enumerate(user_ids)}

    method_order = [
        method
        for method in ACCURACY_METHOD_ORDER
        if any(str(row.get("method")) == method for row in rows)
    ]
    if not method_order:
        print("No methods available for per-user accuracy plot.")
        return

    width = min(0.8 / max(1, len(method_order)), 0.22)
    offsets = {
        method: (idx - (len(method_order) - 1) / 2.0) * width
        for idx, method in enumerate(method_order)
    }

    plt.figure(figsize=(max(10, len(user_ids) * 0.75), 5.5))
    for method in method_order:
        xs: List[float] = []
        ys: List[float] = []
        for row in rows:
            if row.get("method") != method:
                continue
            user_id = str(row.get("user_id", ""))
            if user_id not in user_index:
                continue
            xs.append(float(user_index[user_id]) + offsets[method])
            ys.append(_as_float(row.get("accuracy")))
        plt.bar(
            xs,
            ys,
            width=width,
            label=METHOD_LABELS.get(method, method),
            color=METHOD_COLORS.get(method, "#4E79A7"),
            alpha=0.9,
        )

    plt.xticks(
        list(range(len(user_ids))),
        [_as_user_label(user_id) for user_id in user_ids],
        rotation=45,
        ha="right",
    )
    plt.ylabel("Accuracy")
    plt.title("Per-user Accuracy By Method")
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper right")
    plt.ylim(0.0, 1.05)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _plot_per_user_grouped_stacked(
    path: Path,
    *,
    per_user_rows: Sequence[Mapping[str, Any]],
    value_key: str,
    segment_map: Mapping[str, Sequence[Tuple[str, str, str]]],
    title: str,
    y_label: str,
) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print(f"matplotlib not installed; skipping '{title}' graph.")
        return

    user_ids = [str(row.get("user_id", "")) for row in per_user_rows]
    if not user_ids:
        print(f"No per-user rows available; skipping '{title}' graph.")
        return

    bar_width = 0.24
    offsets = {
        "gemini_baseline": -bar_width,
        "persistent_adapter": 0.0,
        "llm_agent": bar_width,
    }
    used_labels: set[str] = set()
    x_base = [float(idx) for idx in range(len(user_ids))]

    plt.figure(figsize=(max(10, len(user_ids) * 0.8), 6))
    max_total = 0.0
    for method in METHOD_ORDER:
        method_payloads = [
            _as_mapping(_as_mapping(user_row.get(value_key)).get(method))
            for user_row in per_user_rows
        ]
        xs = [idx + offsets[method] for idx in x_base]
        bottoms = [0.0 for _ in x_base]
        for field, segment_label, color in segment_map.get(method, ()):
            values = [_as_float(payload.get(field)) for payload in method_payloads]
            label = segment_label if segment_label not in used_labels else None
            plt.bar(
                xs,
                values,
                width=bar_width,
                bottom=bottoms,
                color=color,
                label=label,
            )
            if label is not None:
                used_labels.add(segment_label)
            bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
        if bottoms:
            max_total = max(max_total, max(bottoms))

    plt.xticks(
        list(range(len(user_ids))),
        [_as_user_label(user_id) for user_id in user_ids],
        rotation=45,
        ha="right",
    )
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    if used_labels:
        plt.legend(loc="upper right", fontsize=8)
    plt.ylim(0.0, max(1.0, max_total * 1.2))
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _normalize_min_max(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def _load_random_baseline_from_scores(
    scores_path: Path,
) -> Tuple[float | None, Dict[str, float]]:
    total_score = 0.0
    total_count = 0
    per_user_total: Dict[str, float] = {}
    per_user_count: Dict[str, int] = {}
    try:
        records = read_jsonl(scores_path)
    except Exception:
        return None, {}

    for record in records:
        methods = record.get("methods")
        if not isinstance(methods, Mapping):
            continue
        random_payload = methods.get("random_baseline")
        if not isinstance(random_payload, Mapping):
            continue
        score_raw = random_payload.get("score")
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            continue

        total_score += score
        total_count += 1

        user_id = str(record.get("user_id", "")).strip()
        if not user_id:
            continue
        per_user_total[user_id] = per_user_total.get(user_id, 0.0) + score
        per_user_count[user_id] = per_user_count.get(user_id, 0) + 1

    overall = (total_score / total_count) if total_count > 0 else None
    per_user = {
        user_id: (per_user_total[user_id] / per_user_count[user_id])
        for user_id in per_user_total
        if per_user_count.get(user_id, 0) > 0
    }
    return overall, per_user


def _inject_random_baseline_per_user(
    per_user_rows: Sequence[Mapping[str, Any]],
    *,
    random_by_user: Mapping[str, float],
) -> List[Dict[str, Any]]:
    if not random_by_user:
        return [dict(row) for row in per_user_rows]

    patched_rows: List[Dict[str, Any]] = []
    for row in per_user_rows:
        user_id = str(row.get("user_id", "")).strip()
        scores = dict(_as_mapping(row.get("scores")))
        if user_id and user_id in random_by_user and scores.get("random_baseline") is None:
            scores["random_baseline"] = float(random_by_user[user_id])
        patched = dict(row)
        patched["scores"] = scores
        patched_rows.append(patched)
    return patched_rows


def run_option1(
    *,
    metrics_payload: Mapping[str, Any],
    output_dir: Path,
    scores_path: Path | None = None,
) -> None:
    total_rows = _extract_total_rows(metrics_payload)
    if not total_rows:
        print("No method totals in metrics.json; skipping persistent option1 graphs.")
        return
    per_user_rows = _extract_per_user_rows(metrics_payload)

    random_accuracy_from_scores: float | None = None
    random_by_user: Dict[str, float] = {}
    if scores_path is not None and scores_path.exists():
        random_accuracy_from_scores, random_by_user = _load_random_baseline_from_scores(scores_path)

    total_accuracy_rows = _build_total_accuracy_rows(total_rows)
    random_payload = _as_mapping(_as_mapping(metrics_payload.get("methods")).get("random_baseline"))
    random_accuracy = (
        _as_float(random_payload.get("accuracy"))
        if random_payload and random_payload.get("accuracy") is not None
        else random_accuracy_from_scores
    )
    if random_accuracy is not None:
        total_accuracy_rows.append(
            {
                "method": "random_baseline",
                "method_label": METHOD_LABELS.get("random_baseline", "random_baseline"),
                "accuracy": float(random_accuracy),
            }
        )
    write_csv(
        output_dir / "persistent_total_accuracy.csv",
        ["method", "method_label", "accuracy"],
        total_accuracy_rows,
    )
    _plot_total_accuracy(output_dir / "persistent_total_accuracy.png", total_accuracy_rows)

    total_timing_rows = _build_total_breakdown_rows(
        total_rows=total_rows,
        value_key="timing",
        segment_map=TIMING_SEGMENTS,
    )
    write_csv(
        output_dir / "persistent_total_timing_breakdown.csv",
        ["method", "method_label", "segment", "field", "value"],
        total_timing_rows,
    )
    _plot_total_stacked(
        output_dir / "persistent_total_timing.png",
        total_rows=total_rows,
        value_key="timing",
        segment_map=TIMING_SEGMENTS,
        y_label="Seconds",
        title="Total Timing Breakdown By Method",
    )

    total_token_rows = _build_total_breakdown_rows(
        total_rows=total_rows,
        value_key="tokens",
        segment_map=TOKEN_SEGMENTS,
    )
    write_csv(
        output_dir / "persistent_total_token_breakdown.csv",
        ["method", "method_label", "segment", "field", "value"],
        total_token_rows,
    )
    _plot_total_stacked(
        output_dir / "persistent_total_tokens.png",
        total_rows=total_rows,
        value_key="tokens",
        segment_map=TOKEN_SEGMENTS,
        y_label="Tokens",
        title="Total Token Breakdown By Method",
    )

    if not per_user_rows:
        print("No per-user metrics in metrics.json; skipping persistent per-user graphs.")
        return

    per_user_rows_for_accuracy = _inject_random_baseline_per_user(
        per_user_rows,
        random_by_user=random_by_user,
    )
    per_user_accuracy_rows = _build_per_user_accuracy_rows(per_user_rows_for_accuracy)
    write_csv(
        output_dir / "persistent_per_user_accuracy.csv",
        ["user_id", "method", "method_label", "accuracy"],
        per_user_accuracy_rows,
    )
    _plot_per_user_accuracy(
        output_dir / "persistent_per_user_accuracy.png",
        per_user_accuracy_rows,
    )

    per_user_timing_rows = _build_per_user_breakdown_rows(
        per_user_rows=per_user_rows,
        value_key="timing",
        segment_map=TIMING_SEGMENTS,
    )
    write_csv(
        output_dir / "persistent_per_user_timing_breakdown.csv",
        ["user_id", "method", "method_label", "segment", "field", "value"],
        per_user_timing_rows,
    )
    _plot_per_user_grouped_stacked(
        output_dir / "persistent_per_user_timing.png",
        per_user_rows=per_user_rows,
        value_key="timing",
        segment_map=TIMING_SEGMENTS,
        title="Per-user Timing Breakdown By Method",
        y_label="Seconds",
    )

    per_user_token_rows = _build_per_user_breakdown_rows(
        per_user_rows=per_user_rows,
        value_key="tokens",
        segment_map=TOKEN_SEGMENTS,
    )
    write_csv(
        output_dir / "persistent_per_user_token_breakdown.csv",
        ["user_id", "method", "method_label", "segment", "field", "value"],
        per_user_token_rows,
    )
    _plot_per_user_grouped_stacked(
        output_dir / "persistent_per_user_tokens.png",
        per_user_rows=per_user_rows,
        value_key="tokens",
        segment_map=TOKEN_SEGMENTS,
        title="Per-user Token Breakdown By Method",
        y_label="Tokens",
    )


def run_option2(*, metrics_payload: Mapping[str, Any], output_dir: Path) -> None:
    total_rows = _extract_total_rows(metrics_payload)
    if not total_rows:
        print("No method totals in metrics.json; skipping persistent option2 graph.")
        return

    by_method = {str(row["method"]): row for row in total_rows}
    accuracy_values = [
        _as_float(_as_mapping(by_method.get(method, {})).get("accuracy"))
        for method in METHOD_ORDER
    ]
    accuracy_relative = _normalize_min_max(accuracy_values)
    token_totals = [
        _token_total_for_method(
            method,
            _as_mapping(_as_mapping(by_method.get(method, {})).get("tokens")),
        )
        for method in METHOD_ORDER
    ]
    timing_totals = [
        _timing_total_for_method(
            method,
            _as_mapping(_as_mapping(by_method.get(method, {})).get("timing")),
        )
        for method in METHOD_ORDER
    ]

    min_tokens = min([value for value in token_totals if value > 0.0], default=0.0)
    min_timing = min([value for value in timing_totals if value > 0.0], default=0.0)
    token_efficiency = [
        (min_tokens / value) if value > 0.0 and min_tokens > 0.0 else 0.0
        for value in token_totals
    ]
    timing_efficiency = [
        (min_timing / value) if value > 0.0 and min_timing > 0.0 else 0.0
        for value in timing_totals
    ]
    rows = []
    for idx, method in enumerate(METHOD_ORDER):
        rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "accuracy": accuracy_values[idx],
                "total_tokens": token_totals[idx],
                "total_seconds": timing_totals[idx],
                "accuracy_relative": accuracy_relative[idx] if idx < len(accuracy_relative) else 0.0,
                "token_efficiency": token_efficiency[idx],
                "timing_efficiency": timing_efficiency[idx],
            }
        )

    write_csv(
        output_dir / "persistent_total_tradeoff.csv",
        [
            "method",
            "method_label",
            "accuracy",
            "total_tokens",
            "total_seconds",
            "accuracy_relative",
            "token_efficiency",
            "timing_efficiency",
        ],
        rows,
    )

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping persistent option2 graph.")
        return

    x = list(range(len(rows)))
    width = 0.24
    accuracy_bars = [row["accuracy_relative"] for row in rows]
    token_bars = [float(row["token_efficiency"]) for row in rows]
    timing_bars = [float(row["timing_efficiency"]) for row in rows]

    plt.figure(figsize=(9, 5.5))
    plt.bar(
        [idx - width for idx in x],
        accuracy_bars,
        width=width,
        label="Relative accuracy (higher better)",
        color="#4E79A7",
    )
    plt.bar(
        x,
        token_bars,
        width=width,
        label="Token efficiency (higher better)",
        color="#59A14F",
    )
    plt.bar(
        [idx + width for idx in x],
        timing_bars,
        width=width,
        label="Time efficiency (higher better)",
        color="#F28E2B",
    )

    plt.xticks(x, [row["method_label"] for row in rows])
    plt.ylabel("Relative score (0-1)")
    plt.ylim(0.0, 1.05)
    plt.title("Option 2: Total Relative Tradeoff")
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "persistent_total_tradeoff.png", dpi=200)
    plt.close()
