"""Utilities for turning experiment logs into chart-friendly datasets.

Legacy Usage:
    python -m manifold_experiments.rag.data /path/to/log_dir

Prefer the shared CLI:
    python -m manifold_experiments.data --experiment rag --log-dir /path/to/log_dir
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError


DATA_ROOT_NAME = "manifold_experiments/rag/data"
RUN_FOLDER_SUFFIX = "_data"


def _repo_root() -> Path:
    """Best-effort attempt to locate the repository root."""

    here = Path(__file__).resolve()
    try:
        return here.parents[2]
    except IndexError:
        return here.parent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize a RAG experiment log directory into structured data outputs.",
    )
    parser.add_argument(
        "log_dir",
        type=str,
        help=(
            "Path to a run directory containing manifest.json and scores.jsonl (plus optional legacy baseline logs)."
        ),
    )
    return parser.parse_args()


def _read_jsonl(path: Path) -> Iterable[Mapping[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")
    with path.open("r", encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            text = raw_line.strip()
            if not text:
                continue
            try:
                yield json.loads(text)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc


def _score_value(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _method_score(record: Mapping[str, Any], method_name: str) -> Optional[float]:
    methods = record.get("methods")
    if not isinstance(methods, Mapping):
        return None
    payload = methods.get(method_name)
    if not isinstance(payload, Mapping):
        return None
    score = payload.get("score")
    if score is None:
        return None
    try:
        return float(score)
    except (TypeError, ValueError):
        return None


def _round_index(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ratio(numerator: float, denominator: int) -> Optional[float]:
    if not denominator:
        return None
    return numerator / denominator


@dataclass
class MethodSummary:
    method_name: str
    use_score_fallback: bool = False
    total_bets: int = 0
    total_correct: float = 0.0
    user_ids: Set[str] = field(default_factory=set)
    round_totals: DefaultDict[int, float] = field(default_factory=lambda: defaultdict(float))
    round_counts: DefaultDict[int, int] = field(default_factory=lambda: defaultdict(int))
    round_users: DefaultDict[int, Set[str]] = field(default_factory=lambda: defaultdict(set))
    per_user_totals: DefaultDict[str, float] = field(default_factory=lambda: defaultdict(float))
    per_user_counts: DefaultDict[str, int] = field(default_factory=lambda: defaultdict(int))

    def register(self, record: Mapping[str, Any]) -> None:
        score = _method_score(record, self.method_name)
        if score is None:
            if not self.use_score_fallback:
                return
            score = _score_value(record.get("score"))

        self.total_bets += 1
        self.total_correct += score

        user_id = record.get("user_id")
        if user_id:
            user_str = str(user_id)
            self.user_ids.add(user_str)
        else:
            user_str = None

        round_idx = _round_index(record.get("round_for_user"))
        if round_idx is None:
            return

        self.round_totals[round_idx] += score
        self.round_counts[round_idx] += 1
        if user_str:
            self.round_users[round_idx].add(user_str)
            self.per_user_totals[user_str] += score
            self.per_user_counts[user_str] += 1


@dataclass
class RandomBaselineSummary:
    total_rounds: int = 0
    total_correct: float = 0.0
    round_totals: DefaultDict[int, float] = field(default_factory=lambda: defaultdict(float))
    round_counts: DefaultDict[int, int] = field(default_factory=lambda: defaultdict(int))

    def register(self, *, score: Optional[float], round_idx: Optional[int]) -> None:
        if score is None or round_idx is None:
            return
        self.total_rounds += 1
        self.total_correct += score
        self.round_totals[round_idx] += score
        self.round_counts[round_idx] += 1


def _summarize_method(
    path: Path,
    *,
    method_name: str,
    use_score_fallback: bool = False,
) -> MethodSummary:
    summary = MethodSummary(method_name=method_name, use_score_fallback=use_score_fallback)
    for record in _read_jsonl(path):
        summary.register(record)
    return summary


def _summarize_random_baseline_from_scores(path: Path) -> RandomBaselineSummary:
    summary = RandomBaselineSummary()
    for record in _read_jsonl(path):
        round_idx = _round_index(record.get("round_for_user"))
        score = _method_score(record, "random_baseline")
        summary.register(score=score, round_idx=round_idx)
    return summary


def _summarize_random_baseline_file(path: Path) -> RandomBaselineSummary:
    summary = RandomBaselineSummary()
    for record in _read_jsonl(path):
        round_idx = _round_index(record.get("round_for_user"))
        score = _score_value(record.get("score"))
        summary.register(score=score, round_idx=round_idx)
    return summary


def _write_metrics(
    destination: Path,
    *,
    run_name: str,
    log_dir: Path,
    rag: MethodSummary,
    llm_baseline: MethodSummary,
    random_baseline: RandomBaselineSummary,
    per_user_accuracy_rows: Sequence[Mapping[str, Any]],
) -> None:
    payload: Dict[str, Any] = {
        "run_name": run_name,
        "log_dir": str(log_dir),
        "user_count": len(rag.user_ids),
        "total_bets": rag.total_bets,
        "rag": {
            "correct_predictions": rag.total_correct,
            "accuracy": _ratio(rag.total_correct, rag.total_bets),
        },
        "llm_baseline": {
            "rounds": llm_baseline.total_bets,
            "correct_predictions": llm_baseline.total_correct,
            "accuracy": _ratio(llm_baseline.total_correct, llm_baseline.total_bets),
        },
        "random_baseline": {
            "rounds": random_baseline.total_rounds,
            "correct_predictions": random_baseline.total_correct,
            "accuracy": _ratio(
                random_baseline.total_correct, random_baseline.total_rounds
            ),
        },
        "per_user_accuracy": list(per_user_accuracy_rows),
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _round_rows(
    *,
    rag: MethodSummary,
    llm_baseline: MethodSummary,
    random_baseline: RandomBaselineSummary,
) -> List[Dict[str, Any]]:
    total_users = len(rag.user_ids)
    if total_users == 0:
        return []
    threshold = math.floor(total_users * 0.5) + 1
    rows: List[Dict[str, Any]] = []
    for round_idx in sorted(rag.round_counts.keys()):
        participants = len(rag.round_users.get(round_idx, set()))
        if participants < threshold:
            continue

        rag_avg = _ratio(rag.round_totals[round_idx], rag.round_counts[round_idx])
        llm_baseline_total = llm_baseline.round_totals.get(round_idx, 0.0)
        llm_baseline_count = llm_baseline.round_counts.get(round_idx, 0)
        llm_baseline_avg = _ratio(llm_baseline_total, llm_baseline_count)
        random_baseline_total = random_baseline.round_totals.get(round_idx, 0.0)
        random_baseline_count = random_baseline.round_counts.get(round_idx, 0)
        random_baseline_avg = _ratio(random_baseline_total, random_baseline_count)

        rows.append(
            {
                "round": round_idx,
                "participants": participants,
                "participant_threshold": threshold,
                "rag_avg_score": rag_avg,
                "llm_baseline_avg_score": llm_baseline_avg,
                "random_baseline_avg_score": random_baseline_avg,
            }
        )
    return rows


def _write_round_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "round",
        "participants",
        "participant_threshold",
        "rag_avg_score",
        "llm_baseline_avg_score",
        "random_baseline_avg_score",
    ]
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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


def _plot_rounds(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("No valid round rows; skipping graph generation.")
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping graph generation.")
        return

    xs = [row["round"] for row in rows]
    rag_scores = [
        (row["rag_avg_score"] if row["rag_avg_score"] is not None else math.nan) for row in rows
    ]
    llm_baseline_scores = [
        (
            row["llm_baseline_avg_score"]
            if row["llm_baseline_avg_score"] is not None
            else math.nan
        )
        for row in rows
    ]
    random_baseline_scores = [
        (
            row["random_baseline_avg_score"]
            if row["random_baseline_avg_score"] is not None
            else math.nan
        )
        for row in rows
    ]

    rag_smoothed = _smooth_series(xs, rag_scores)
    llm_baseline_smoothed = _smooth_series(xs, llm_baseline_scores)
    random_baseline_smoothed = _smooth_series(xs, random_baseline_scores)

    plt.figure(figsize=(10, 6))
    plt.plot(xs, rag_scores, label="RAG (raw)", linewidth=1.2, alpha=0.35)
    plt.plot(
        xs,
        llm_baseline_scores,
        label="LLM Baseline (raw)",
        linewidth=1.2,
        alpha=0.35,
    )
    plt.plot(
        xs,
        random_baseline_scores,
        label="Random Baseline (raw)",
        linewidth=1.2,
        alpha=0.35,
    )
    plt.plot(xs, rag_smoothed, label="RAG (smoothed)", linewidth=2.4)
    plt.plot(
        xs,
        llm_baseline_smoothed,
        label="LLM Baseline (smoothed)",
        linewidth=2.4,
    )
    plt.plot(
        xs,
        random_baseline_smoothed,
        label="Random Baseline (smoothed)",
        linewidth=2.4,
    )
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


def _prepare_output_dir(run_name: str) -> Path:
    root = _repo_root() / DATA_ROOT_NAME
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{run_name}{RUN_FOLDER_SUFFIX}"
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _copy_manifest(log_dir: Path, destination_dir: Path) -> None:
    manifest_path = log_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {log_dir}")
    shutil.copy2(manifest_path, destination_dir / "manifest.json")


def _load_postgres_uri() -> Optional[str]:
    dotenv_path = Path(__file__).with_name(".env")
    load_dotenv(dotenv_path=dotenv_path, override=False)
    return os.environ.get("POSTGRES_URI")


def _fetch_comment_counts(postgres_uri: Optional[str]) -> Dict[str, int]:
    if not postgres_uri:
        return {}
    try:
        engine: Engine = create_engine(postgres_uri)
    except Exception as exc:  # pragma: no cover - connection errors
        print(f"Unable to create engine for comment counts: {exc}")
        return {}

    query = text(
        """
        SELECT su.user_id, COUNT(c.id) AS comment_count
        FROM strong_users su
        LEFT JOIN comments_clean c ON c.user_id = su.user_id
        GROUP BY su.user_id
        """
    )
    counts: Dict[str, int] = {}
    try:
        with engine.connect() as conn:
            for row in conn.execute(query):
                mapping = row._mapping
                counts[str(mapping["user_id"])] = int(mapping["comment_count"] or 0)
    except SQLAlchemyError as exc:  # pragma: no cover - defensive
        print(f"Failed to fetch comment counts: {exc}")
    finally:
        engine.dispose()
    return counts


def _per_user_accuracy_rows(
    summary: MethodSummary, comment_counts: Mapping[str, int]
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user_id, total in summary.per_user_totals.items():
        rounds = summary.per_user_counts.get(user_id, 0)
        accuracy = _ratio(total, rounds) if rounds else None
        rows.append(
            {
                "user_id": user_id,
                "rounds": rounds,
                "rag_accuracy": accuracy,
                "comment_count": comment_counts.get(user_id),
            }
        )
    rows.sort(key=lambda row: (row["comment_count"] is None, row.get("comment_count", 0)))
    return rows


def _per_user_method_points(
    rag: MethodSummary,
    llm_baseline: MethodSummary,
    random_baseline: MethodSummary,
) -> List[Dict[str, Any]]:
    def _method_rows(summary: MethodSummary, label: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for user_id, total in summary.per_user_totals.items():
            rounds = summary.per_user_counts.get(user_id, 0)
            accuracy = _ratio(total, rounds) if rounds else None
            rows.append(
                {
                    "user_id": user_id,
                    "method": label,
                    "rounds": rounds,
                    "accuracy": accuracy,
                }
            )
        return rows

    rows = (
        _method_rows(rag, "llm_rag_baseline")
        + _method_rows(llm_baseline, "llm_baseline")
        + _method_rows(random_baseline, "random_baseline")
    )
    rows = [row for row in rows if row.get("accuracy") is not None]
    return rows


def _write_user_comment_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = ["user_id", "comment_count", "rounds", "rag_accuracy"]
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_user_comment_correlation(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("No per-user rows available for comment correlation plot.")
        return
    valid = [
        (row["comment_count"], row["rag_accuracy"])
        for row in rows
        if row.get("comment_count") is not None and row.get("rag_accuracy") is not None
    ]
    if len(valid) < 2:
        print("Not enough data to plot comment correlation; need at least two users with counts.")
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping comment correlation graph.")
        return

    xs = [float(v[0]) for v in valid]
    ys = [float(v[1]) for v in valid]

    plt.figure(figsize=(10, 6))
    plt.scatter(xs, ys, alpha=0.4, label="Users")

    try:
        import numpy as np  # type: ignore

        coeffs = np.polyfit(xs, ys, 1)
        trend_x = [min(xs), max(xs)]
        trend_y = [coeffs[0] * x + coeffs[1] for x in trend_x]
        plt.plot(trend_x, trend_y, color="red", linewidth=2, label="Trend line")
    except Exception:  # pragma: no cover - numpy optional
        pass

    plt.xlabel("User comment count")
    plt.ylabel("Average LLM RAG accuracy")
    plt.title("Comment Count vs. RAG Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _write_user_method_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = ["user_id", "method", "rounds", "accuracy"]
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_user_method_scores(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("No per-user method rows available for method scatter plot.")
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not installed; skipping per-user method graph.")
        return

    methods = sorted({row["method"] for row in rows})
    user_index = {user_id: idx for idx, user_id in enumerate({row["user_id"] for row in rows})}
    colors = {
        "llm_rag_baseline": "tab:blue",
        "llm_baseline": "tab:orange",
        "random_baseline": "tab:green",
    }

    plt.figure(figsize=(10, 6))
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        xs = [user_index[row["user_id"]] for row in method_rows]
        ys = [row["accuracy"] for row in method_rows]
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


def main() -> None:
    args = _parse_args()
    log_dir = Path(args.log_dir).expanduser().resolve()
    if not log_dir.is_dir():
        raise SystemExit(f"Provided log_dir is not a directory: {log_dir}")

    scores_path = log_dir / "scores.jsonl"
    if not scores_path.exists():
        raise SystemExit(f"Missing scores.jsonl in {log_dir}")

    rag_summary = _summarize_method(
        scores_path, method_name="llm_rag_baseline", use_score_fallback=True
    )
    llm_baseline_summary = _summarize_method(scores_path, method_name="llm_baseline")
    random_method_summary = _summarize_method(scores_path, method_name="random_baseline")
    random_baseline_summary = _summarize_random_baseline_from_scores(scores_path)

    if random_baseline_summary.total_rounds == 0:
        for fallback_name in ("random_ground_truth.jsonl", "ground_truth.jsonl"):
            fallback_path = log_dir / fallback_name
            if fallback_path.exists():
                if fallback_name == "ground_truth.jsonl":
                    print(
                        "Found legacy ground_truth.jsonl; using it for random baseline data."
                    )
                random_baseline_summary = _summarize_random_baseline_file(fallback_path)
                break
        else:
            print(
                "Warning: no random baseline data found in scores.jsonl or legacy files;"
                " metrics will show zeros for random baseline."
            )

    run_name = log_dir.name
    output_dir = _prepare_output_dir(run_name)
    _copy_manifest(log_dir, output_dir)

    postgres_uri = _load_postgres_uri()
    if postgres_uri:
        comment_counts = _fetch_comment_counts(postgres_uri)
        if not comment_counts:
            print("Unable to retrieve comment counts; comment correlation plot may be empty.")
    else:
        comment_counts = {}
        print("POSTGRES_URI not found in environment/.env; skipping comment count lookup.")

    per_user_rows = _per_user_accuracy_rows(rag_summary, comment_counts)
    per_user_method_rows = _per_user_method_points(
        rag_summary, llm_baseline_summary, random_method_summary
    )

    metrics_path = output_dir / "overall_metrics.json"
    _write_metrics(
        metrics_path,
        run_name=run_name,
        log_dir=log_dir,
        rag=rag_summary,
        llm_baseline=llm_baseline_summary,
        random_baseline=random_baseline_summary,
        per_user_accuracy_rows=per_user_rows,
    )

    round_rows = _round_rows(
        rag=rag_summary,
        llm_baseline=llm_baseline_summary,
        random_baseline=random_baseline_summary,
    )
    round_csv_path = output_dir / "cumulative_rounds.csv"
    _write_round_csv(round_csv_path, round_rows)
    _plot_rounds(output_dir / "cumulative_rounds.png", round_rows)

    correlation_csv = output_dir / "user_comment_correlation.csv"
    _write_user_comment_csv(correlation_csv, per_user_rows)
    _plot_user_comment_correlation(output_dir / "user_comment_correlation.png", per_user_rows)

    method_csv = output_dir / "user_method_scores.csv"
    _write_user_method_csv(method_csv, per_user_method_rows)
    _plot_user_method_scores(output_dir / "user_method_scores.png", per_user_method_rows)

    print(
        f"Wrote manifest, metrics, cumulative rounds, comment correlation, and method scatter plots to {output_dir}"
    )


if __name__ == "__main__":
    main()
