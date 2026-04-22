"""Split-half method improvement plot (per-user delta by method)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Mapping, Sequence, Tuple

from ..data_helpers import read_jsonl, round_index, score_value, write_csv

MIN_ROUNDS = 100
METHOD_KEYS = (
    "llm_rag",
    "llm_rag_baseline",  # legacy name
    "llm_lora",
    "persistent_adapter",
    "llm_baseline",
    "gemini_baseline",
    "llm_agent",
    "random_baseline",
)


def run(*, scores_path: Path, output_dir: Path) -> None:
    user_round_counts: DefaultDict[str, int] = defaultdict(int)
    records: List[Tuple[str, int, Mapping[str, object]]] = []

    for record in read_jsonl(scores_path):
        user_id = record.get("user_id")
        round_for_user = round_index(record.get("round_for_user"))
        methods = record.get("methods")
        if not isinstance(user_id, str) or round_for_user is None or not isinstance(methods, Mapping):
            continue
        user_round_counts[user_id] += 1
        records.append((user_id, round_for_user, methods))

    eligible_users = {user for user, count in user_round_counts.items() if count >= MIN_ROUNDS}
    if not eligible_users:
        print(f"No users with >= {MIN_ROUNDS} rounds; skipping split-half improvement graph.")
        return

    first_half: DefaultDict[Tuple[str, str], List[float]] = defaultdict(list)
    second_half: DefaultDict[Tuple[str, str], List[float]] = defaultdict(list)

    for user_id, round_idx, methods in records:
        total_rounds = user_round_counts[user_id]
        if total_rounds < MIN_ROUNDS:
            continue
        half_point = total_rounds / 2.0
        for method_name, payload in methods.items():
            if method_name not in METHOD_KEYS:
                continue
            if not isinstance(payload, Mapping):
                continue
            raw_score = payload.get("score")
            if raw_score is None:
                continue
            score = score_value(raw_score)
            bucket = first_half if round_idx <= half_point else second_half
            bucket[(user_id, method_name)].append(score)

    rows: List[Dict[str, object]] = []
    deltas_by_method: DefaultDict[str, List[float]] = defaultdict(list)
    for key in set(first_half.keys()) | set(second_half.keys()):
        user_id, method = key
        if user_id not in eligible_users:
            continue
        scores_first = first_half.get(key, [])
        scores_second = second_half.get(key, [])
        if not scores_first or not scores_second:
            continue
        acc_first = sum(scores_first) / len(scores_first)
        acc_second = sum(scores_second) / len(scores_second)
        delta = acc_second - acc_first
        deltas_by_method[method].append(delta)
        rows.append(
            {
                "user_id": user_id,
                "method": method,
                "rounds_first_half": len(scores_first),
                "rounds_second_half": len(scores_second),
                "accuracy_first_half": acc_first,
                "accuracy_second_half": acc_second,
                "delta": delta,
            }
        )

    if not rows:
        print("No split-half data after filtering; skipping improvement graph.")
        return

    csv_path = output_dir / "method_split_half_improvement.csv"
    fieldnames = [
        "user_id",
        "method",
        "rounds_first_half",
        "rounds_second_half",
        "accuracy_first_half",
        "accuracy_second_half",
        "delta",
    ]
    write_csv(csv_path, fieldnames, rows)
    _plot_split_half(output_dir / "method_split_half_improvement.png", deltas_by_method)


def _plot_split_half(path: Path, deltas_by_method: Mapping[str, Sequence[float]]) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        print("matplotlib/numpy not installed; skipping split-half improvement graph.")
        return

    preferred_order = [
        "random_baseline",
        "llm_baseline",
        "gemini_baseline",
        "llm_agent",
        "llm_rag",
        "llm_rag_baseline",
        "llm_lora",
        "persistent_adapter",
    ]
    methods = list(deltas_by_method.keys())
    ordered_methods = [m for m in preferred_order if m in methods] + [m for m in methods if m not in preferred_order]

    labels: List[str] = []
    data: List[Sequence[float]] = []
    for method in ordered_methods:
        deltas = [float(val) for val in deltas_by_method[method] if val is not None]
        if not deltas:
            continue
        labels.append(method.replace("_", " "))
        data.append(deltas)

    if not data:
        print("No delta values available for split-half plot.")
        return

    plt.figure(figsize=(10, 6))
    positions = np.arange(1, len(labels) + 1)
    plt.boxplot(data, positions=positions, labels=labels, showfliers=False)

    # Overlay jittered deltas.
    for idx, deltas in enumerate(data, start=1):
        jitter = (np.random.rand(len(deltas)) - 0.5) * 0.15
        plt.scatter(np.full(len(deltas), idx) + jitter, deltas, alpha=0.4, s=14, color="gray")

    plt.axhline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.7, label="No change")
    plt.xlabel("Method")
    plt.ylabel("Accuracy delta (second half - first half)")
    plt.title(f"Split-half improvement by method (users with >= {MIN_ROUNDS} rounds)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
