"""One-off training analysis for the persistent experiment.

This script joins the persistent experiment metrics with the linked
persistent-training artifacts and renders report-friendly summaries.

Outputs:
- ``persistent_training_user_summary.csv``: joined per-user summary
- ``persistent_training_epoch_summary.csv``: per-epoch cohort summary
- ``persistent_training_epoch_lambda_summary.csv``: per-epoch/per-lambda summary
- ``persistent_training_horizon_table.csv``: horizon-oriented table sorted by
  experiment score
- ``persistent_training_val_vs_experiment.png``: per-user best validation vs
  experiment persistent-adapter score
- ``persistent_training_horizon.png``: hours to best validation score vs hours
  spent training after the best epoch
- ``persistent_training_epoch_lambda_heatmaps.png``: epoch/lambda selection
  counts and mean validation score heatmaps
- ``persistent_training_horizon_table.png``: rendered table companion to the
  horizon plot
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "sn-personalization-matplotlib"),
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(__file__).resolve().parent
RUN_FOLDER_SUFFIX = "_data"
DOCUMENT_DIR_MARKERS: frozenset[str] = frozenset(
    {
        "project_presentation",
        "project_proposal",
        "project_report",
    }
)
DEFAULT_EXPERIMENT_LOG_DIR = (
    REPO_ROOT
    / "manifold_experiments"
    / "persistent_experiment"
    / "logs"
    / "persistent-experiment"
)
DEFAULT_EXCLUDED_USER_IDS: frozenset[str] = frozenset(
    {
        "gIQ6gmJBOacQH0JkEUDGXVCKMXu2",
    }
)
LAMBDA_GRID: tuple[float, ...] = (0.0, 0.33, 0.66, 1.0)
LAMBDA_COLORS: Dict[float, str] = {
    0.0: "#9C755F",
    0.33: "#4E79A7",
    0.66: "#59A14F",
    1.0: "#E15759",
}
STOP_REASON_COLORS: Dict[str, str] = {
    "ema_stop": "#E15759",
    "early_stopping": "#4E79A7",
    "epoch_target_reached": "#59A14F",
    "unknown": "#9C755F",
}
STOP_REASON_MARKERS: Dict[str, str] = {
    "ema_stop": "o",
    "early_stopping": "s",
    "epoch_target_reached": "^",
    "unknown": "D",
}


class AnalysisConfig(BaseModel):
    """Runtime config for the one-off training analysis."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    experiment_log_dir: Path = DEFAULT_EXPERIMENT_LOG_DIR
    training_log_dir: Optional[Path] = None
    output_dir: Optional[Path] = None
    render_plots: bool = True
    exclude_user_ids: List[str] = Field(
        default_factory=lambda: sorted(DEFAULT_EXCLUDED_USER_IDS)
    )


class UserSummaryRow(BaseModel):
    """Joined per-user metrics across training and experiment artifacts."""

    display_user: str
    user_id: str
    train_count: int
    val_count: int
    test_ids_count: Optional[int] = None
    experimental_rounds: Optional[int] = None
    best_epoch: int
    selected_epoch_index: Optional[int] = None
    epochs_completed: int
    best_lambda: float
    selected_eval_lambda: Optional[float] = None
    last_lambda_star: Optional[float] = None
    final_ema_lambda: Optional[float] = None
    best_val_score: float
    final_val_score: Optional[float] = None
    experimental_score: Optional[float] = None
    experimental_minus_best_val: Optional[float] = None
    total_training_hours: float
    hours_to_best: float
    hours_after_best: float
    total_training_tokens_millions: float
    stop_reason: str
    checkpoint_tag: Optional[str] = None


class EpochSummaryRow(BaseModel):
    """Per-epoch cohort summary."""

    epoch_index: int
    active_user_count: int
    improved_user_count: int
    converged_user_count: int
    mean_val_star: float
    mean_ema_lambda: float


class EpochLambdaSummaryRow(BaseModel):
    """Per-epoch/per-lambda cohort summary."""

    epoch_index: int
    lambda_value: float
    selected_user_count: int
    mean_validation_score: float


class HorizonTableRow(BaseModel):
    """Compact table companion to the horizon plot."""

    display_user: str
    experimental_score: Optional[float] = None
    epochs_completed: int
    best_epoch: int
    best_lambda: float
    best_val_score: float
    total_training_hours: float
    hours_to_best: float
    hours_after_best: float
    stop_reason: str


class PlottingUnavailableError(RuntimeError):
    """Raised when matplotlib-backed rendering is not available."""


def _load_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise PlottingUnavailableError(
            "matplotlib is required to render persistent training plots."
        ) from exc

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass
    return plt


def _load_json(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _resolve_output_dir(config: AnalysisConfig) -> Path:
    if config.output_dir is not None:
        output_dir = config.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    run_name = config.experiment_log_dir.resolve().name
    base = DATA_ROOT / "persistent_experiment" / "data"
    base.mkdir(parents=True, exist_ok=True)
    output_dir = base / f"{run_name}{RUN_FOLDER_SUFFIX}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _copy_manifest(log_dir: Path, destination: Path) -> None:
    manifest_path = log_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {log_dir}")
    shutil.copy2(manifest_path, destination / "manifest.json")


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _resolve_repo_relative_candidate(repo_relative_path: Path) -> Optional[Path]:
    candidates: list[Path] = [(REPO_ROOT / repo_relative_path).resolve()]
    if repo_relative_path.parts and repo_relative_path.parts[0] in DOCUMENT_DIR_MARKERS:
        candidates.append((REPO_ROOT / "documents" / repo_relative_path).resolve())
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _remap_repo_relative_path(path: Path) -> Optional[Path]:
    parts = list(path.parts)
    for marker in ("manifold_experiments", *sorted(DOCUMENT_DIR_MARKERS)):
        if marker in parts:
            index = parts.index(marker)
            candidate = _resolve_repo_relative_candidate(Path(*parts[index:]))
            if candidate is not None:
                return candidate
    if REPO_ROOT.name in parts:
        index = parts.index(REPO_ROOT.name)
        candidate = _resolve_repo_relative_candidate(Path(*parts[index + 1 :]))
        if candidate is not None:
            return candidate
    return None


def _resolve_training_log_dir(
    experiment_manifest: Mapping[str, Any],
    *,
    training_log_dir_override: Optional[Path],
) -> Path:
    if training_log_dir_override is not None:
        candidate = training_log_dir_override.expanduser().resolve()
        if candidate.is_dir():
            return candidate
        raise ValueError(f"Provided training_log_dir does not exist: {candidate}")

    config_block = experiment_manifest.get("config")
    config_mapping = config_block if isinstance(config_block, Mapping) else {}
    candidates = [
        experiment_manifest.get("training_run_dir"),
        config_mapping.get("training_run_dir"),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(str(candidate)).expanduser()
        if path.is_dir():
            return path.resolve()
        remapped = _remap_repo_relative_path(path)
        if remapped is not None and remapped.is_dir():
            return remapped
    raise ValueError("Could not resolve training_run_dir from persistent experiment manifest.")


def _display_aliases(user_ids: Sequence[str]) -> Dict[str, str]:
    return {
        user_id: f"U{index:02d}"
        for index, user_id in enumerate(sorted(user_ids), start=1)
    }


def _as_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _stop_reason(training_user: Mapping[str, Any]) -> str:
    checkpoint_meta = training_user.get("checkpoint_meta")
    if isinstance(checkpoint_meta, Mapping):
        reason = checkpoint_meta.get("requested_deactivation_reason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip()
    last_error = training_user.get("last_error")
    if isinstance(last_error, str) and last_error.strip():
        return last_error.strip()
    return "unknown"


def _iter_epoch_payloads(epoch_dir: Path) -> Iterable[Mapping[str, Any]]:
    for path in sorted(epoch_dir.glob("epoch_*.json")):
        payload = _load_json(path)
        yield payload


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(fmean(values))


def _pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = _mean(xs)
    mean_y = _mean(ys)
    centered_products = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    sum_sq_x = sum((x - mean_x) ** 2 for x in xs)
    sum_sq_y = sum((y - mean_y) ** 2 for y in ys)
    if sum_sq_x <= 0.0 or sum_sq_y <= 0.0:
        return None
    return centered_products / math.sqrt(sum_sq_x * sum_sq_y)


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _cell_color(column_name: str, value: Any) -> tuple[float, float, float]:
    if column_name == "experimental_score" and isinstance(value, (int, float)):
        clamped = min(max(float(value), 0.0), 1.0)
        return (1.0 - 0.65 * clamped, 0.93, 0.90 - 0.35 * clamped)
    if column_name == "best_val_score" and isinstance(value, (int, float)):
        clamped = min(max(float(value), 0.0), 1.0)
        return (0.90 - 0.30 * clamped, 0.96, 1.0 - 0.25 * clamped)
    return (1.0, 1.0, 1.0)


def build_rows(
    *,
    experiment_log_dir: Path,
    training_log_dir_override: Optional[Path],
    exclude_user_ids: Sequence[str],
) -> tuple[List[UserSummaryRow], List[EpochSummaryRow], List[EpochLambdaSummaryRow]]:
    experiment_manifest = _load_json(experiment_log_dir / "manifest.json")
    experiment_metrics = _load_json(experiment_log_dir / "metrics.json")
    training_log_dir = _resolve_training_log_dir(
        experiment_manifest,
        training_log_dir_override=training_log_dir_override,
    )
    training_summary = _load_json(training_log_dir / "run_summary.json")

    metrics_per_user_raw = experiment_metrics.get("per_user_accuracy")
    if not isinstance(metrics_per_user_raw, list):
        raise ValueError("Expected metrics.json to contain a per_user_accuracy list.")
    metrics_by_user: Dict[str, Mapping[str, Any]] = {}
    for row in metrics_per_user_raw:
        if not isinstance(row, Mapping):
            continue
        user_id = str(row.get("user_id", "")).strip()
        if not user_id:
            continue
        metrics_by_user[user_id] = row

    training_users_raw = training_summary.get("users")
    if not isinstance(training_users_raw, Mapping):
        raise ValueError("Expected run_summary.json to contain a users mapping.")

    excluded_user_ids_set = set(exclude_user_ids)
    all_user_ids = list(training_users_raw.keys())
    aliases = _display_aliases(all_user_ids)
    filtered_user_ids = [
        user_id for user_id in all_user_ids if user_id not in excluded_user_ids_set
    ]

    epoch_summary_accumulator: Dict[int, Dict[str, List[float] | int]] = defaultdict(
        lambda: {
            "val_star": [],
            "ema_lambda": [],
            "active_user_count": 0,
            "improved_user_count": 0,
            "converged_user_count": 0,
        }
    )
    epoch_lambda_metric_values: Dict[tuple[int, float], List[float]] = defaultdict(list)
    epoch_lambda_selection_counts: Dict[tuple[int, float], int] = defaultdict(int)

    user_rows: List[UserSummaryRow] = []
    for user_id in filtered_user_ids:
        training_user_raw = training_users_raw.get(user_id)
        if not isinstance(training_user_raw, Mapping):
            raise ValueError(f"Training summary row for user '{user_id}' is invalid.")
        metrics_row = metrics_by_user.get(user_id)

        split_payload = _load_json(training_log_dir / "users" / user_id / "splits.json")
        split_counts = split_payload.get("counts")
        if not isinstance(split_counts, Mapping):
            raise ValueError(f"Missing counts block in splits.json for user '{user_id}'.")
        train_count = _as_int(split_counts.get("train"))
        val_count = _as_int(split_counts.get("val"))
        if train_count is None or val_count is None:
            raise ValueError(f"Invalid train/val counts in splits.json for user '{user_id}'.")

        epochs = list(_iter_epoch_payloads(training_log_dir / "users" / user_id / "epochs"))
        if not epochs:
            raise ValueError(f"No epoch payloads found for user '{user_id}'.")
        best_epoch = _as_int(training_user_raw.get("best_epoch"))
        if best_epoch is None or best_epoch < 1:
            raise ValueError(f"Invalid best_epoch for user '{user_id}'.")
        epochs_completed = _as_int(training_user_raw.get("epochs_completed"))
        if epochs_completed is None or epochs_completed < 1:
            raise ValueError(f"Invalid epochs_completed for user '{user_id}'.")

        hours_to_best = 0.0
        hours_after_best = 0.0
        for epoch_payload in epochs:
            epoch_index = _as_int(epoch_payload.get("epoch_index"))
            if epoch_index is None:
                raise ValueError(f"Epoch payload missing epoch_index for user '{user_id}'.")
            epoch_seconds = _as_float(epoch_payload.get("epoch_total_training_seconds"))
            if epoch_seconds is None:
                raise ValueError(
                    f"Epoch payload missing epoch_total_training_seconds for user '{user_id}'."
                )
            epoch_hours = epoch_seconds / 3600.0
            if epoch_index <= best_epoch:
                hours_to_best += epoch_hours
            else:
                hours_after_best += epoch_hours

            epoch_summary = epoch_summary_accumulator[epoch_index]
            epoch_summary["active_user_count"] = int(epoch_summary["active_user_count"]) + 1
            if bool(epoch_payload.get("improved")):
                epoch_summary["improved_user_count"] = int(epoch_summary["improved_user_count"]) + 1
            if bool(epoch_payload.get("ema_converged")):
                epoch_summary["converged_user_count"] = int(
                    epoch_summary["converged_user_count"]
                ) + 1

            val_star = _as_float(epoch_payload.get("val_star"))
            ema_lambda = _as_float(epoch_payload.get("ema_lambda"))
            lambda_star = _as_float(epoch_payload.get("lambda_star"))
            if val_star is None or ema_lambda is None or lambda_star is None:
                raise ValueError(
                    f"Epoch payload missing val_star/ema_lambda/lambda_star for user '{user_id}'."
                )
            cast_val_star = epoch_summary["val_star"]
            cast_ema_lambda = epoch_summary["ema_lambda"]
            if isinstance(cast_val_star, list):
                cast_val_star.append(val_star)
            if isinstance(cast_ema_lambda, list):
                cast_ema_lambda.append(ema_lambda)

            epoch_lambda_selection_counts[(epoch_index, lambda_star)] += 1
            lambda_metrics = epoch_payload.get("lambda_metrics")
            if not isinstance(lambda_metrics, Mapping):
                raise ValueError(
                    f"Epoch payload missing lambda_metrics mapping for user '{user_id}'."
                )
            for lambda_key, score_raw in lambda_metrics.items():
                lambda_value = _as_float(lambda_key)
                lambda_score = _as_float(score_raw)
                if lambda_value is None or lambda_score is None:
                    continue
                epoch_lambda_metric_values[(epoch_index, lambda_value)].append(lambda_score)

        checkpoint_meta = training_user_raw.get("checkpoint_meta")
        if not isinstance(checkpoint_meta, Mapping):
            raise ValueError(f"Missing checkpoint_meta for user '{user_id}'.")
        validation = checkpoint_meta.get("validation")
        if not isinstance(validation, Mapping):
            raise ValueError(f"Missing checkpoint_meta.validation for user '{user_id}'.")

        best_val_score = _as_float(training_user_raw.get("best_val_metric"))
        best_lambda = _as_float(training_user_raw.get("best_lambda"))
        total_training_seconds = _as_float(training_user_raw.get("total_training_seconds"))
        if (
            best_val_score is None
            or best_lambda is None
            or total_training_seconds is None
        ):
            raise ValueError(f"Missing best score/lambda/time fields for user '{user_id}'.")

        training_tokens_total = None
        training_token_usage = checkpoint_meta.get("training_token_usage")
        if isinstance(training_token_usage, Mapping):
            training_tokens_total = _as_float(training_token_usage.get("total_tokens"))

        experimental_score = None
        selected_epoch_index = None
        selected_eval_lambda = None
        test_ids_count = None
        experimental_rounds = None
        checkpoint_tag = None
        if isinstance(metrics_row, Mapping):
            scores = metrics_row.get("scores")
            if isinstance(scores, Mapping):
                experimental_score = _as_float(scores.get("persistent_adapter"))
            selected_epoch_index = _as_int(metrics_row.get("selected_epoch_index"))
            selected_eval_lambda = _as_float(metrics_row.get("lambda_value"))
            test_ids_count = _as_int(metrics_row.get("test_ids_count"))
            experimental_rounds = _as_int(metrics_row.get("rounds"))
            checkpoint_tag = (
                str(metrics_row.get("checkpoint_tag"))
                if metrics_row.get("checkpoint_tag") is not None
                else None
            )
            if selected_epoch_index is not None and selected_epoch_index != best_epoch:
                raise ValueError(
                    f"Experiment selected_epoch_index={selected_epoch_index} does not "
                    f"match training best_epoch={best_epoch} for user '{user_id}'."
                )

        experimental_minus_best_val = None
        if experimental_score is not None:
            experimental_minus_best_val = experimental_score - best_val_score

        user_rows.append(
            UserSummaryRow(
                display_user=aliases[user_id],
                user_id=user_id,
                train_count=train_count,
                val_count=val_count,
                test_ids_count=test_ids_count,
                experimental_rounds=experimental_rounds,
                best_epoch=best_epoch,
                selected_epoch_index=selected_epoch_index,
                epochs_completed=epochs_completed,
                best_lambda=best_lambda,
                selected_eval_lambda=selected_eval_lambda,
                last_lambda_star=_as_float(validation.get("lambda_star")),
                final_ema_lambda=_as_float(checkpoint_meta.get("ema_lambda")),
                best_val_score=best_val_score,
                final_val_score=_as_float(validation.get("val_star")),
                experimental_score=experimental_score,
                experimental_minus_best_val=experimental_minus_best_val,
                total_training_hours=total_training_seconds / 3600.0,
                hours_to_best=hours_to_best,
                hours_after_best=hours_after_best,
                total_training_tokens_millions=(training_tokens_total or 0.0) / 1_000_000.0,
                stop_reason=_stop_reason(training_user_raw),
                checkpoint_tag=checkpoint_tag,
            )
        )

    epoch_rows: List[EpochSummaryRow] = []
    for epoch_index in sorted(epoch_summary_accumulator):
        acc = epoch_summary_accumulator[epoch_index]
        val_scores = acc["val_star"] if isinstance(acc["val_star"], list) else []
        ema_lambdas = acc["ema_lambda"] if isinstance(acc["ema_lambda"], list) else []
        epoch_rows.append(
            EpochSummaryRow(
                epoch_index=epoch_index,
                active_user_count=int(acc["active_user_count"]),
                improved_user_count=int(acc["improved_user_count"]),
                converged_user_count=int(acc["converged_user_count"]),
                mean_val_star=_mean(val_scores),
                mean_ema_lambda=_mean(ema_lambdas),
            )
        )

    epoch_lambda_rows: List[EpochLambdaSummaryRow] = []
    epoch_indices = sorted({epoch for epoch, _ in epoch_lambda_selection_counts.keys()})
    for epoch_index in epoch_indices:
        for lambda_value in LAMBDA_GRID:
            epoch_lambda_rows.append(
                EpochLambdaSummaryRow(
                    epoch_index=epoch_index,
                    lambda_value=lambda_value,
                    selected_user_count=epoch_lambda_selection_counts.get(
                        (epoch_index, lambda_value),
                        0,
                    ),
                    mean_validation_score=_mean(
                        epoch_lambda_metric_values.get((epoch_index, lambda_value), [])
                    ),
                )
            )

    user_rows.sort(key=lambda row: row.total_training_hours, reverse=True)
    return user_rows, epoch_rows, epoch_lambda_rows


def build_horizon_table_rows(rows: Sequence[UserSummaryRow]) -> List[HorizonTableRow]:
    table_rows = [
        HorizonTableRow(
            display_user=row.display_user,
            experimental_score=row.experimental_score,
            epochs_completed=row.epochs_completed,
            best_epoch=row.best_epoch,
            best_lambda=row.best_lambda,
            best_val_score=row.best_val_score,
            total_training_hours=row.total_training_hours,
            hours_to_best=row.hours_to_best,
            hours_after_best=row.hours_after_best,
            stop_reason=row.stop_reason,
        )
        for row in rows
    ]
    table_rows.sort(
        key=lambda row: (
            row.experimental_score is None,
            -(float(row.experimental_score) if row.experimental_score is not None else -1.0),
            row.display_user,
        )
    )
    return table_rows


def _write_rows(path: Path, rows: Sequence[BaseModel]) -> None:
    if not rows:
        raise RuntimeError(f"No rows available for {path.name}.")
    _write_csv(
        path,
        fieldnames=list(rows[0].model_dump().keys()),
        rows=[row.model_dump() for row in rows],
    )


def plot_val_vs_experiment(
    *,
    rows: Sequence[UserSummaryRow],
    path: Path,
) -> None:
    plot_rows = [row for row in rows if row.experimental_score is not None]
    if not plot_rows:
        raise RuntimeError("No experimental scores available for validation-vs-experiment plot.")

    plot_rows = sorted(
        plot_rows,
        key=lambda row: (
            row.experimental_minus_best_val
            if row.experimental_minus_best_val is not None
            else -999.0
        ),
    )

    plt = _load_pyplot()
    figure_height = max(5.0, 0.5 * len(plot_rows))
    fig, ax = plt.subplots(figsize=(11, figure_height))
    best_scores = [row.best_val_score for row in plot_rows]
    experimental_scores = [float(row.experimental_score or 0.0) for row in plot_rows]
    pearson_correlation = _pearson_correlation(best_scores, experimental_scores)

    y_positions = list(range(len(plot_rows)))
    for idx, row in enumerate(plot_rows):
        best_score = row.best_val_score
        experimental_score = float(row.experimental_score or 0.0)
        line_color = "#59A14F" if experimental_score >= best_score else "#E15759"
        ax.plot(
            [best_score, experimental_score],
            [idx, idx],
            color=line_color,
            linewidth=2.4,
            alpha=0.85,
        )
        ax.scatter(best_score, idx, color="#4E79A7", s=58, zorder=3)
        ax.scatter(experimental_score, idx, color="#59A14F", s=58, zorder=3)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([row.display_user for row in plot_rows])
    ax.set_xlabel("Score")
    ax.set_ylabel("User")
    ax.set_xlim(0.0, 1.0)
    ax.set_title("Best Validation Score vs Experiment Persistent Adapter Score")
    ax.grid(axis="x", alpha=0.3)

    from matplotlib.lines import Line2D  # type: ignore

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4E79A7", markersize=8, label="Best validation"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#59A14F", markersize=8, label="Experiment"),
    ]
    ax.legend(handles=legend_handles, loc="lower right")
    if pearson_correlation is not None:
        fig.text(
            0.5,
            0.01,
            f"Pearson correlation = {pearson_correlation:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#1F2933",
        )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_training_horizon(
    *,
    rows: Sequence[UserSummaryRow],
    path: Path,
) -> None:
    if not rows:
        raise RuntimeError("No rows available for training horizon plot.")

    plot_rows = sorted(rows, key=lambda row: row.total_training_hours, reverse=True)
    plt = _load_pyplot()
    figure_height = max(5.0, 0.5 * len(plot_rows))
    fig, ax = plt.subplots(figsize=(12, figure_height))

    labels = [row.display_user for row in plot_rows]
    y_positions = list(range(len(plot_rows)))
    hours_to_best = [row.hours_to_best for row in plot_rows]
    hours_after_best = [row.hours_after_best for row in plot_rows]
    ax.barh(y_positions, hours_to_best, color="#4E79A7", label="Hours to best validation")
    ax.barh(
        y_positions,
        hours_after_best,
        left=hours_to_best,
        color="#D9DEE3",
        label="Hours after best validation",
    )

    for idx, row in enumerate(plot_rows):
        marker = STOP_REASON_MARKERS.get(row.stop_reason, STOP_REASON_MARKERS["unknown"])
        color = LAMBDA_COLORS.get(round(row.best_lambda, 2), "#333333")
        ax.scatter(
            row.total_training_hours,
            idx,
            marker=marker,
            color=color,
            edgecolors="#1F2933",
            linewidths=0.7,
            s=72,
            zorder=3,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Training time (hours)")
    ax.set_ylabel("User")
    ax.set_title("Per-user Training Horizon and Stop Point")
    ax.grid(axis="x", alpha=0.3)

    from matplotlib.lines import Line2D  # type: ignore

    lambda_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=LAMBDA_COLORS[lambda_value],
            markeredgecolor="#1F2933",
            markersize=8,
            label=f"best λ={lambda_value:.2f}",
        )
        for lambda_value in LAMBDA_GRID
    ]
    reason_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="w",
            markerfacecolor="#A0AAB4",
            markeredgecolor="#1F2933",
            markersize=8,
            label=reason.replace("_", " "),
        )
        for reason, marker in STOP_REASON_MARKERS.items()
        if any(row.stop_reason == reason for row in plot_rows)
    ]
    ax.legend(
        handles=[
            Line2D([0], [0], color="#4E79A7", linewidth=8, label="Hours to best validation"),
            Line2D([0], [0], color="#D9DEE3", linewidth=8, label="Hours after best validation"),
            *lambda_handles,
            *reason_handles,
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        fontsize=8,
        ncol=3,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_epoch_lambda_heatmaps(
    *,
    epoch_rows: Sequence[EpochSummaryRow],
    epoch_lambda_rows: Sequence[EpochLambdaSummaryRow],
    path: Path,
) -> None:
    if not epoch_rows or not epoch_lambda_rows:
        raise RuntimeError("No epoch data available for epoch/lambda heatmaps.")

    plt = _load_pyplot()
    from matplotlib import colors as mcolors  # type: ignore

    epoch_indices = [row.epoch_index for row in epoch_rows]
    count_matrix: List[List[float]] = []
    mean_matrix: List[List[float]] = []
    for lambda_value in LAMBDA_GRID:
        count_row: List[float] = []
        mean_row: List[float] = []
        for epoch_index in epoch_indices:
            matching = [
                row
                for row in epoch_lambda_rows
                if row.epoch_index == epoch_index and abs(row.lambda_value - lambda_value) <= 1e-9
            ]
            if not matching:
                count_row.append(0.0)
                mean_row.append(float("nan"))
                continue
            count_row.append(float(matching[0].selected_user_count))
            mean_row.append(float(matching[0].mean_validation_score))
        count_matrix.append(count_row)
        mean_matrix.append(mean_row)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), constrained_layout=True)
    count_ax, mean_ax = axes

    count_image = count_ax.imshow(
        count_matrix,
        aspect="auto",
        cmap="Blues",
        origin="lower",
        norm=mcolors.Normalize(vmin=0.0, vmax=max(max(row) for row in count_matrix) or 1.0),
    )
    mean_image = mean_ax.imshow(
        mean_matrix,
        aspect="auto",
        cmap="YlGn",
        origin="lower",
        norm=mcolors.Normalize(vmin=0.0, vmax=1.0),
    )

    for row_index, lambda_value in enumerate(LAMBDA_GRID):
        for col_index, epoch_index in enumerate(epoch_indices):
            count_value = int(count_matrix[row_index][col_index])
            mean_value = mean_matrix[row_index][col_index]
            count_ax.text(
                col_index,
                row_index,
                str(count_value),
                ha="center",
                va="center",
                fontsize=9,
                color="#0F172A" if count_value < 8 else "white",
            )
            mean_ax.text(
                col_index,
                row_index,
                f"{mean_value:.3f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="#0F172A" if mean_value < 0.65 else "white",
            )

    for axis, title in (
        (count_ax, "Users selecting λ*"),
        (mean_ax, "Mean validation score at λ"),
    ):
        axis.set_xticks(list(range(len(epoch_indices))))
        axis.set_xticklabels(epoch_indices)
        axis.set_yticks(list(range(len(LAMBDA_GRID))))
        axis.set_yticklabels([f"{value:.2f}" for value in LAMBDA_GRID])
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Lambda")
        axis.set_title(title)

    fig.suptitle("Training Epoch/Lambda Dynamics", fontsize=14)
    fig.colorbar(count_image, ax=count_ax, fraction=0.046, pad=0.04)
    fig.colorbar(mean_image, ax=mean_ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def render_horizon_table(
    *,
    rows: Sequence[HorizonTableRow],
    path: Path,
) -> None:
    if not rows:
        raise RuntimeError("No rows available for horizon table.")

    plt = _load_pyplot()
    columns = [
        "display_user",
        "experimental_score",
        "epochs_completed",
        "best_epoch",
        "best_lambda",
        "best_val_score",
        "total_training_hours",
        "hours_to_best",
        "hours_after_best",
        "stop_reason",
    ]
    labels = {
        "display_user": "User",
        "experimental_score": "Experiment score",
        "epochs_completed": "Epochs",
        "best_epoch": "Best epoch",
        "best_lambda": "Best λ",
        "best_val_score": "Best val",
        "total_training_hours": "Train hrs",
        "hours_to_best": "Hrs to best",
        "hours_after_best": "Hrs after best",
        "stop_reason": "Stop reason",
    }

    cell_rows = [
        [_format_cell(getattr(row, column)) for column in columns]
        for row in rows
    ]

    fig_height = max(6.0, 0.42 * len(rows) + 1.8)
    fig, ax = plt.subplots(figsize=(13.5, fig_height))
    ax.axis("off")
    ax.set_title(
        "Persistent Training Horizon Table (sorted by experiment score)",
        fontsize=14,
        fontweight="bold",
        pad=18,
    )

    table = ax.table(
        cellText=cell_rows,
        colLabels=[labels[column] for column in columns],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1.0, 1.34)

    for (row_index, col_index), cell in table.get_celld().items():
        if row_index == 0:
            cell.set_facecolor("#1F2933")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.set_edgecolor("#D9DEE3")
            continue
        column_name = columns[col_index]
        value = getattr(rows[row_index - 1], column_name)
        cell.set_facecolor(_cell_color(column_name, value))
        cell.set_edgecolor("#D9DEE3")

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def print_summary(
    *,
    user_rows: Sequence[UserSummaryRow],
    epoch_rows: Sequence[EpochSummaryRow],
    output_dir: Path,
) -> None:
    print(
        f"Wrote persistent training analysis to {output_dir} "
        f"for {len(user_rows)} users across {len(epoch_rows)} epochs."
    )
    plot_rows = [row for row in user_rows if row.experimental_minus_best_val is not None]
    if plot_rows:
        largest_gap = min(
            plot_rows,
            key=lambda row: float(row.experimental_minus_best_val or 0.0),
        )
        mean_gap = _mean(
            [float(row.experimental_minus_best_val or 0.0) for row in plot_rows]
        )
        print(
            "Mean experimental-minus-best-validation gap:",
            f"{mean_gap:.4f}",
        )
        print(
            "Largest experiment drop:",
            largest_gap.user_id,
            f"{float(largest_gap.experimental_minus_best_val or 0.0):.4f}",
        )
    if user_rows:
        longest_after_best = max(user_rows, key=lambda row: row.hours_after_best)
        print(
            "Most post-peak training time:",
            longest_after_best.user_id,
            f"{longest_after_best.hours_after_best:.2f}h after best epoch",
        )
        top_experiment = max(
            (
                row for row in user_rows
                if row.experimental_score is not None
            ),
            key=lambda row: float(row.experimental_score or 0.0),
            default=None,
        )
        if top_experiment is not None:
            print(
                "Top experiment score:",
                top_experiment.user_id,
                f"{float(top_experiment.experimental_score or 0.0):.4f}",
            )


def parse_args() -> AnalysisConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Join persistent experiment metrics to persistent training logs and "
            "render report-ready diagnostics."
        )
    )
    parser.add_argument(
        "--experiment-log-dir",
        type=Path,
        default=DEFAULT_EXPERIMENT_LOG_DIR,
        help="Path to persistent_experiment log directory containing manifest.json and metrics.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated CSV and PNG outputs.",
    )
    parser.add_argument(
        "--training-log-dir",
        type=Path,
        default=None,
        help="Optional override for the linked persistent_training log directory.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Write CSV outputs only.",
    )
    parser.add_argument(
        "--exclude-user-id",
        action="append",
        default=[],
        help="Optional user_id to exclude. Can be repeated.",
    )
    args = parser.parse_args()
    return AnalysisConfig(
        experiment_log_dir=args.experiment_log_dir,
        training_log_dir=args.training_log_dir,
        output_dir=args.output_dir,
        render_plots=not bool(args.skip_plots),
        exclude_user_ids=sorted(
            {
                *DEFAULT_EXCLUDED_USER_IDS,
                *(str(user_id) for user_id in args.exclude_user_id),
            }
        ),
    )


def main() -> None:
    config = parse_args()
    experiment_log_dir = config.experiment_log_dir.expanduser().resolve()
    if not experiment_log_dir.is_dir():
        raise SystemExit(f"Experiment log dir does not exist: {experiment_log_dir}")

    output_dir = _resolve_output_dir(config)
    if (experiment_log_dir / "manifest.json").exists():
        _copy_manifest(experiment_log_dir, output_dir)

    user_rows, epoch_rows, epoch_lambda_rows = build_rows(
        experiment_log_dir=experiment_log_dir,
        training_log_dir_override=config.training_log_dir,
        exclude_user_ids=config.exclude_user_ids,
    )
    horizon_table_rows = build_horizon_table_rows(user_rows)

    _write_rows(output_dir / "persistent_training_user_summary.csv", user_rows)
    _write_rows(output_dir / "persistent_training_epoch_summary.csv", epoch_rows)
    _write_rows(
        output_dir / "persistent_training_epoch_lambda_summary.csv",
        epoch_lambda_rows,
    )
    _write_rows(
        output_dir / "persistent_training_horizon_table.csv",
        horizon_table_rows,
    )

    if config.render_plots:
        plot_val_vs_experiment(
            rows=user_rows,
            path=output_dir / "persistent_training_val_vs_experiment.png",
        )
        plot_training_horizon(
            rows=user_rows,
            path=output_dir / "persistent_training_horizon.png",
        )
        plot_epoch_lambda_heatmaps(
            epoch_rows=epoch_rows,
            epoch_lambda_rows=epoch_lambda_rows,
            path=output_dir / "persistent_training_epoch_lambda_heatmaps.png",
        )
        render_horizon_table(
            rows=horizon_table_rows,
            path=output_dir / "persistent_training_horizon_table.png",
        )

    print_summary(user_rows=user_rows, epoch_rows=epoch_rows, output_dir=output_dir)


if __name__ == "__main__":  # pragma: no cover
    main()
