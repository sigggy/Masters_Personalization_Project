"""Across-user method accuracy distribution (box/jitter), filtered by rounds."""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping, Sequence

from ..data_helpers import write_csv

MIN_ROUNDS = 100


def run(*, per_user_method_rows: List[Mapping[str, object]], output_dir: Path) -> None:
    filtered = [
        row
        for row in per_user_method_rows
        if isinstance(row.get("rounds"), int) and row.get("rounds", 0) >= MIN_ROUNDS
    ]
    if not filtered:
        print(f"No users with >= {MIN_ROUNDS} rounds; skipping method accuracy distribution.")
        return

    csv_path = output_dir / "method_accuracy_distribution.csv"
    fieldnames = ["user_id", "method", "rounds", "accuracy"]
    write_csv(csv_path, fieldnames, filtered)
    _plot_accuracy_distribution(output_dir / "method_accuracy_distribution.png", filtered)


def _plot_accuracy_distribution(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        print("matplotlib/numpy not installed; skipping method accuracy distribution graph.")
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
    methods_found = [str(row["method"]) for row in rows if row.get("method") is not None]
    unique_methods = list(dict.fromkeys(methods_found))  # preserve discovery order
    ordered_methods = [m for m in preferred_order if m in unique_methods] + [
        m for m in unique_methods if m not in preferred_order
    ]
    data = []
    labels = []
    for method in ordered_methods:
        accs = [
            float(row["accuracy"])
            for row in rows
            if row.get("method") == method and isinstance(row.get("accuracy"), (int, float))
        ]
        if accs:
            data.append(accs)
            labels.append(method.replace("_", " "))

    if not data:
        print("No accuracy values available for method distribution plot.")
        return

    plt.figure(figsize=(10, 6))
    positions = np.arange(1, len(labels) + 1)
    plt.boxplot(data, positions=positions, labels=labels, showfliers=False)

    # Overlay jittered points for individual users.
    for idx, accs in enumerate(data, start=1):
        jitter = (np.random.rand(len(accs)) - 0.5) * 0.15
        plt.scatter(np.full(len(accs), idx) + jitter, accs, alpha=0.35, s=12, color="gray")

    plt.axhline(0, color="black", linewidth=1, alpha=0.5)
    plt.ylim(-0.05, 1.05)
    plt.xlabel("Method")
    plt.ylabel("Per-user accuracy")
    plt.title(f"Per-user accuracy distribution (users with >= {MIN_ROUNDS} rounds)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
