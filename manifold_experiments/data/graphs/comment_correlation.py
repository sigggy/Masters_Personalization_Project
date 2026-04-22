"""Comment-count correlation graph for RAG experiments."""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping

from ..data_helpers import write_csv


def run(*, per_user_rows: List[Mapping[str, object]], output_dir: Path) -> None:
    csv_path = output_dir / "user_comment_correlation.csv"
    fieldnames = ["user_id", "comment_count", "rounds", "rag_accuracy"]
    write_csv(csv_path, fieldnames, per_user_rows)
    _plot_comment_correlation(output_dir / "user_comment_correlation.png", per_user_rows)


def _plot_comment_correlation(path: Path, rows: List[Mapping[str, object]]) -> None:
    xs: List[float] = []
    ys: List[float] = []
    for row in rows:
        comment_val = row.get("comment_count")
        rag_val = row.get("rag_accuracy")
        if isinstance(comment_val, (int, float)) and isinstance(rag_val, (int, float)):
            xs.append(float(comment_val))
            ys.append(float(rag_val))

    if len(xs) < 2:
        print("Not enough data to plot comment correlation; need at least two users with counts.")
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping comment correlation graph.")
        return

    plt.figure(figsize=(10, 6))
    plt.scatter(xs, ys, alpha=0.4, label="Users")

    try:
        import numpy as np  # type: ignore

        coeffs = np.polyfit(xs, ys, 1)
        trend_x = [min(xs), max(xs)]
        trend_y = [coeffs[0] * x + coeffs[1] for x in trend_x]
        plt.plot(trend_x, trend_y, color="red", linewidth=2, label="Trend line")
    except Exception:  # pragma: no cover
        pass

    plt.xlabel("User comment count")
    plt.ylabel("Average LLM RAG accuracy")
    plt.title("Comment Count vs. RAG Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
