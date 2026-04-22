"""Per-user method accuracy scatter plot."""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping, Set

from ..data_helpers import write_csv


def run(*, per_user_method_rows: List[Mapping[str, object]], output_dir: Path) -> None:
    csv_path = output_dir / "user_method_scores.csv"
    fieldnames = ["user_id", "method", "rounds", "accuracy"]
    write_csv(csv_path, fieldnames, per_user_method_rows)
    _plot_user_method_scores(output_dir / "user_method_scores.png", per_user_method_rows)


def _plot_user_method_scores(path: Path, rows: List[Mapping[str, object]]) -> None:
    if not rows:
        print("No per-user method rows available for method scatter plot.")
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping per-user method graph.")
        return

    method_set: Set[str] = {str(row["method"]) for row in rows if row.get("method") is not None}
    user_set: Set[str] = {str(row["user_id"]) for row in rows if row.get("user_id") is not None}
    methods = sorted(method_set)
    user_ids = sorted(user_set)
    index_lookup = {user_id: idx for idx, user_id in enumerate(user_ids)}
    colors = {
        "llm_rag": "tab:blue",
        "llm_rag_baseline": "tab:blue",
        "llm_lora": "tab:purple",
        "persistent_adapter": "tab:purple",
        "llm_baseline": "tab:orange",
        "llm_agent": "tab:red",
        "gemini_baseline": "tab:olive",
        "random_baseline": "tab:green",
    }

    plt.figure(figsize=(10, 6))
    for method in methods:
        method_rows = [row for row in rows if row.get("method") == method]
        if not method_rows:
            continue
        xs: List[int] = []
        ys: List[float] = []
        for row in method_rows:
            user_val = row.get("user_id")
            accuracy = row.get("accuracy")
            if not isinstance(user_val, str) or user_val not in index_lookup:
                continue
            if not isinstance(accuracy, (int, float)):
                continue
            xs.append(index_lookup[user_val])
            ys.append(float(accuracy))
        plt.scatter(
            xs,
            ys,
            label=method.replace("_", " ").title(),
            alpha=0.5,
            color=colors.get(method, None),
        )

    plt.xlabel("User index")
    plt.ylabel("Average accuracy")
    plt.title("Per-user accuracy by method")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
