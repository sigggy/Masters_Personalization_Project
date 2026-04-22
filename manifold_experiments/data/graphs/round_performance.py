"""Round-level performance graph for experiment methods."""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping
import math

from ..data_helpers import (
    MethodSummary,
    RandomBaselineSummary,
    method_column_name,
    round_rows,
    write_csv,
)


def run(
    *,
    primary_summary: MethodSummary,
    method_summaries: Mapping[str, MethodSummary],
    random_baseline_summary: RandomBaselineSummary,
    output_dir: Path,
) -> None:
    method_summaries = {
        name: summary for name, summary in method_summaries.items() if name != "random_baseline"
    }
    method_order = [
        name for name, summary in method_summaries.items() if summary.total_bets > 0
    ]
    if random_baseline_summary.total_rounds and "random_baseline" not in method_order:
        method_order.append("random_baseline")

    rows = round_rows(
        primary_summary,
        method_summaries,
        random_baseline_summary,
        method_order=method_order,
    )
    csv_path = output_dir / "cumulative_rounds.csv"
    fieldnames = [
        "round",
        "participants",
        "participant_threshold",
    ] + [method_column_name(name) for name in method_order]
    write_csv(csv_path, fieldnames, rows)
    _plot_rounds(output_dir / "cumulative_rounds.png", rows, method_order)

def _plot_rounds(path: Path, rows: List[dict], method_order: List[str]) -> None:
    if not rows:
        print("No valid round rows; skipping graph generation.")
        return
    if not method_order:
        print("No method series available for round graph; skipping graph generation.")
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping graph generation.")
        return

    xs = [row["round"] for row in rows]

    plt.figure(figsize=(10, 6))
    for method_name in method_order:
        col = method_column_name(method_name)
        raw_scores: List[float] = []
        for row in rows:
            value = row.get(col)
            raw_scores.append(float(value) if isinstance(value, (int, float)) else math.nan)
        smoothed = _smooth_series(xs, raw_scores)
        label = method_name.replace("_", " ")
        plt.plot(xs, raw_scores, label=f"{label} (raw)", linewidth=1.2, alpha=0.35)
        plt.plot(xs, smoothed, label=f"{label} (smoothed)", linewidth=2.4)
    plt.xlabel("Round #")
    plt.ylabel("Average score")
    plt.title("Average Score per Valid Round")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    ticks = list(range(0, (max(xs) // 25 + 2) * 25, 25)) if xs else []
    if ticks:
        plt.xticks(ticks)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _smooth_series(xs: List[int], ys: List[float], window: int = 15) -> List[float]:
    if window <= 1 or not ys:
        return ys
    half = window // 2
    smoothed: List[float] = []
    for idx in range(len(ys)):
        start = max(0, idx - half)
        end = min(len(ys) - 1, idx + half)
        window_vals = [ys[j] for j in range(start, end + 1) if not math.isnan(ys[j])]
        if not window_vals:
            smoothed.append(math.nan)
        else:
            smoothed.append(sum(window_vals) / len(window_vals))
    return smoothed
