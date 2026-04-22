"""One-off persistent-experiment score analysis built directly from ``scores.jsonl``.

This script is a post-processing companion to ``strongest_user_static_analysis.py``.
It only depends on the saved score rows, so it can be run after the experiment
is complete even when the underlying models cannot be rerun.

Outputs:
- ``persistent_method_summary.csv``: overall per-method accuracy and attempts
- ``persistent_pairwise_summary.csv``: paired correctness contingency tables and
  McNemar statistics for the focal method against comparison methods
- ``persistent_user_accuracy.csv``: per-user average scores and paired win/loss
  counts for the focal method
- ``persistent_round_bin_accuracy.csv``: accuracy by round-for-user bin
- ``persistent_memory_split.csv``: accuracy split by compactor memory state
- ``persistent_round_bin_accuracy.png``: line chart of accuracy over round bins
- ``persistent_user_delta_vs_gemini_baseline.png``: per-user focal lift over
  Gemini baseline
- ``persistent_user_delta_vs_llm_agent.png``: per-user focal lift over agent
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean, stdev
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "sn-personalization-matplotlib"),
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCORES_PATH = (
    REPO_ROOT
    / "manifold_experiments"
    / "persistent_experiment"
    / "logs"
    / "persistent-experiment"
    / "scores.jsonl"
)
DEFAULT_COMPARISON_METHODS: tuple[str, ...] = (
    "gemini_baseline",
    "llm_agent",
)
KNOWN_METHOD_ORDER: tuple[str, ...] = (
    "random_baseline",
    "gemini_baseline",
    "persistent_adapter",
    "llm_agent",
)
METHOD_LABELS: Dict[str, str] = {
    "random_baseline": "Random baseline",
    "gemini_baseline": "Gemini baseline",
    "persistent_adapter": "Persistent adapter",
    "llm_agent": "Agent",
}
METHOD_COLORS: Dict[str, str] = {
    "random_baseline": "#9C755F",
    "gemini_baseline": "#4E79A7",
    "persistent_adapter": "#59A14F",
    "llm_agent": "#E15759",
}
DEFAULT_EXCLUDED_USER_IDS: frozenset[str] = frozenset(
    {
        "gIQ6gmJBOacQH0JkEUDGXVCKMXu2",
    }
)


class AnalysisConfig(BaseModel):
    """Runtime config for the one-off persistent score analysis."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    scores_path: Path = DEFAULT_SCORES_PATH
    output_dir: Path
    focal_method: str = "persistent_adapter"
    comparison_methods: List[str] = Field(
        default_factory=lambda: list(DEFAULT_COMPARISON_METHODS)
    )
    round_bin_size: int = Field(default=100, gt=0)
    render_plots: bool = True
    exclude_user_ids: List[str] = Field(
        default_factory=lambda: sorted(DEFAULT_EXCLUDED_USER_IDS)
    )


class CompactorState(BaseModel):
    """Subset of compactor state used for memory-state slicing."""

    model_config = ConfigDict(extra="ignore")

    bets_memory_chars: int = 0
    comments_memory_chars: int = 0
    safe_bets_buffer_count: int = 0
    safe_comments_buffer_count: int = 0
    step_index: Optional[int] = None


class MethodScore(BaseModel):
    """Per-method payload saved inside one ``scores.jsonl`` row."""

    model_config = ConfigDict(extra="ignore")

    score: float
    attempts: Optional[int] = None
    choice_count: Optional[int] = None
    matching_choices: Optional[int] = None


class ScoreRecord(BaseModel):
    """Validated score record read from ``scores.jsonl``."""

    model_config = ConfigDict(extra="ignore")

    user_id: str
    round_for_user: int
    round_global: int
    ground_truth: str
    methods: Dict[str, MethodScore]
    compactor: CompactorState = Field(default_factory=CompactorState)
    adapter_prompt_mode: Optional[str] = None


class OverallMethodRow(BaseModel):
    """Overall score summary for one method."""

    method: str
    method_label: str
    rounds: int
    total_score: float
    mean_score: float
    std_score: Optional[float] = None
    mean_attempts: Optional[float] = None


class PairwiseSummaryRow(BaseModel):
    """Paired correctness summary for focal method vs one comparison method."""

    focal_method: str
    focal_label: str
    comparison_method: str
    comparison_label: str
    pair_rounds: int
    focal_accuracy: float
    comparison_accuracy: float
    accuracy_delta: float
    both_correct: int
    focal_only_correct: int
    comparison_only_correct: int
    both_wrong: int
    focal_wins: int
    focal_losses: int
    ties: int
    discordant_rounds: int
    mcnemar_chi2_cc: Optional[float] = None
    mcnemar_p_value: Optional[float] = None


class PerUserAccuracyRow(BaseModel):
    """Per-user average score summary for the persistent run."""

    user_id: str
    display_user: str
    rounds: int
    max_round_for_user: int
    random_baseline_score: Optional[float] = None
    gemini_baseline_score: Optional[float] = None
    persistent_adapter_score: Optional[float] = None
    llm_agent_score: Optional[float] = None
    avg_score_non_random_methods: Optional[float] = None
    persistent_minus_gemini: Optional[float] = None
    persistent_minus_llm_agent: Optional[float] = None
    persistent_wins_vs_gemini: int = 0
    persistent_losses_vs_gemini: int = 0
    persistent_ties_vs_gemini: int = 0
    persistent_wins_vs_llm_agent: int = 0
    persistent_losses_vs_llm_agent: int = 0
    persistent_ties_vs_llm_agent: int = 0


class RoundBinAccuracyRow(BaseModel):
    """Accuracy aggregated by round-for-user bin and method."""

    round_bin_start: int
    round_bin_end: int
    round_bin_label: str
    method: str
    method_label: str
    rounds: int
    user_count: int
    mean_score: float


class MemorySplitRow(BaseModel):
    """Accuracy aggregated by memory-state slice and method."""

    split_name: str
    split_label: str
    method: str
    method_label: str
    rounds: int
    mean_score: float


@dataclass
class UserAccumulator:
    """Mutable accumulator used before materializing per-user output rows."""

    rounds: int = 0
    max_round_for_user: int = 0
    method_totals: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    method_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    pairwise_counts: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: {"wins": 0, "losses": 0, "ties": 0})
    )


@dataclass(frozen=True)
class MemorySplitDefinition:
    """Named predicate used for compactor-memory slices."""

    name: str
    label: str
    predicate: Callable[[CompactorState], bool]


def parse_args() -> AnalysisConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Build post-run persistent-experiment score analysis directly from "
            "scores.jsonl."
        )
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=DEFAULT_SCORES_PATH,
        help="Path to persistent_experiment scores.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for CSV and PNG outputs.",
    )
    parser.add_argument(
        "--focal-method",
        default="persistent_adapter",
        help="Method used as the left-hand side for pairwise comparisons.",
    )
    parser.add_argument(
        "--comparison-method",
        dest="comparison_methods",
        action="append",
        default=None,
        help=(
            "Comparison method to evaluate against the focal method. Repeat this "
            "flag to compare against multiple methods."
        ),
    )
    parser.add_argument(
        "--round-bin-size",
        type=int,
        default=100,
        help="Number of per-user rounds to include in each round bin.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Write CSV outputs only and skip PNG rendering.",
    )
    parser.add_argument(
        "--exclude-user-id",
        dest="exclude_user_ids",
        action="append",
        default=None,
        help=(
            "User id to exclude from the analysis. Repeat this flag for multiple "
            "users."
        ),
    )
    parser.add_argument(
        "--include-default-excluded-users",
        action="store_true",
        help=(
            "Do not exclude the default persistent-experiment outlier user. "
            "By default this script matches the repo's persistent graph filters."
        ),
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            REPO_ROOT
            / "manifold_experiments"
            / "data"
            / "persistent_experiment"
            / "data"
            / f"{args.scores_path.parent.name}_score_analysis"
        )

    comparison_methods = args.comparison_methods or list(DEFAULT_COMPARISON_METHODS)

    exclude_user_ids: List[str]
    if args.include_default_excluded_users:
        exclude_user_ids = list(args.exclude_user_ids or [])
    else:
        exclude_user_ids = sorted(
            set(DEFAULT_EXCLUDED_USER_IDS).union(args.exclude_user_ids or [])
        )

    return AnalysisConfig.model_validate(
        {
            "scores_path": args.scores_path,
            "output_dir": output_dir,
            "focal_method": args.focal_method,
            "comparison_methods": comparison_methods,
            "round_bin_size": args.round_bin_size,
            "render_plots": not args.skip_plots,
            "exclude_user_ids": exclude_user_ids,
        }
    )


class PlottingUnavailableError(RuntimeError):
    """Raised when matplotlib-backed rendering is not available."""


def _load_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise PlottingUnavailableError(
            "matplotlib is required to render persistent score analysis plots."
        ) from exc

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass
    return plt


def read_jsonl(path: Path) -> Iterable[Mapping[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")
    with path.open("r", encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            text_line = raw_line.strip()
            if not text_line:
                continue
            try:
                payload = json.loads(text_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
            if not isinstance(payload, Mapping):
                raise ValueError(f"Expected JSON object on line {line_number} of {path}")
            yield payload


def write_csv(path: Path, rows: Sequence[BaseModel]) -> None:
    if not rows:
        raise ValueError(f"Cannot write CSV with zero rows: {path}")
    fieldnames = list(rows[0].model_dump().keys())
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump(mode="json"))


def load_records(scores_path: Path, *, excluded_user_ids: Sequence[str]) -> List[ScoreRecord]:
    excluded = set(excluded_user_ids)
    records: List[ScoreRecord] = []
    for line_number, payload in enumerate(read_jsonl(scores_path), start=1):
        try:
            record = ScoreRecord.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid persistent score row on line {line_number} of {scores_path}"
            ) from exc
        if record.user_id in excluded:
            continue
        records.append(record)
    if not records:
        raise RuntimeError(f"No usable score rows found in {scores_path}")
    return records


def method_label(method_name: str) -> str:
    return METHOD_LABELS.get(method_name, method_name.replace("_", " ").title())


def short_user_label(user_id: str) -> str:
    return user_id[:10] if user_id else "unknown"


def discovered_methods(records: Sequence[ScoreRecord]) -> List[str]:
    names = {method_name for record in records for method_name in record.methods}
    return ordered_method_names(names)


def ordered_method_names(method_names: Iterable[str]) -> List[str]:
    names = {name for name in method_names}
    ordered = [method for method in KNOWN_METHOD_ORDER if method in names]
    extras = sorted(name for name in names if name not in KNOWN_METHOD_ORDER)
    return [*ordered, *extras]


def validate_requested_methods(
    *,
    records: Sequence[ScoreRecord],
    focal_method: str,
    comparison_methods: Sequence[str],
) -> None:
    available_methods = set(discovered_methods(records))
    requested_methods = {focal_method, *comparison_methods}
    missing_methods = sorted(requested_methods.difference(available_methods))
    if missing_methods:
        raise RuntimeError(
            "Requested methods are missing from scores.jsonl: "
            + ", ".join(missing_methods)
        )


def _mean(values: Sequence[float]) -> Optional[float]:
    return fmean(values) if values else None


def _std(values: Sequence[float]) -> Optional[float]:
    return stdev(values) if len(values) > 1 else None


def _binary_indicator(score: float) -> Optional[int]:
    if math.isclose(score, 0.0, abs_tol=1e-9):
        return 0
    if math.isclose(score, 1.0, abs_tol=1e-9):
        return 1
    return None


def _mcnemar_stats(focal_only: int, comparison_only: int) -> tuple[Optional[float], Optional[float]]:
    discordant = focal_only + comparison_only
    if discordant == 0:
        return 0.0, 1.0
    chi_square = ((abs(focal_only - comparison_only) - 1.0) ** 2) / discordant
    p_value = math.erfc(math.sqrt(chi_square / 2.0))
    return chi_square, p_value


def build_method_summary_rows(records: Sequence[ScoreRecord]) -> List[OverallMethodRow]:
    ordered_methods = discovered_methods(records)
    score_values: dict[str, List[float]] = defaultdict(list)
    attempt_values: dict[str, List[int]] = defaultdict(list)

    for record in records:
        for method_name, payload in record.methods.items():
            score_values[method_name].append(payload.score)
            if payload.attempts is not None:
                attempt_values[method_name].append(payload.attempts)

    rows: List[OverallMethodRow] = []
    for method_name in ordered_methods:
        scores = score_values[method_name]
        mean_score = _mean(scores)
        if mean_score is None:
            raise RuntimeError(f"No score values found for method {method_name}")
        rows.append(
            OverallMethodRow(
                method=method_name,
                method_label=method_label(method_name),
                rounds=len(scores),
                total_score=float(sum(scores)),
                mean_score=float(mean_score),
                std_score=_std(scores),
                mean_attempts=_mean(attempt_values.get(method_name, [])),
            )
        )
    return rows


def build_pairwise_summary_rows(
    *,
    records: Sequence[ScoreRecord],
    focal_method: str,
    comparison_methods: Sequence[str],
) -> List[PairwiseSummaryRow]:
    rows: List[PairwiseSummaryRow] = []
    for comparison_method in comparison_methods:
        focal_scores: List[float] = []
        comparison_scores: List[float] = []
        both_correct = 0
        focal_only_correct = 0
        comparison_only_correct = 0
        both_wrong = 0
        focal_wins = 0
        focal_losses = 0
        ties = 0

        for record in records:
            focal_payload = record.methods.get(focal_method)
            comparison_payload = record.methods.get(comparison_method)
            if focal_payload is None or comparison_payload is None:
                continue

            focal_score = focal_payload.score
            comparison_score = comparison_payload.score
            focal_scores.append(focal_score)
            comparison_scores.append(comparison_score)

            if focal_score > comparison_score:
                focal_wins += 1
            elif focal_score < comparison_score:
                focal_losses += 1
            else:
                ties += 1

            focal_binary = _binary_indicator(focal_score)
            comparison_binary = _binary_indicator(comparison_score)
            if focal_binary is None or comparison_binary is None:
                raise RuntimeError(
                    "Pairwise contingency analysis requires binary correctness "
                    f"scores, but found non-binary values in {focal_method} vs "
                    f"{comparison_method}."
                )
            if focal_binary == 1 and comparison_binary == 1:
                both_correct += 1
            elif focal_binary == 1 and comparison_binary == 0:
                focal_only_correct += 1
            elif focal_binary == 0 and comparison_binary == 1:
                comparison_only_correct += 1
            else:
                both_wrong += 1

        if not focal_scores or not comparison_scores:
            raise RuntimeError(
                f"No overlapping score rows found for {focal_method} vs {comparison_method}"
            )

        focal_accuracy = _mean(focal_scores)
        comparison_accuracy = _mean(comparison_scores)
        if focal_accuracy is None or comparison_accuracy is None:
            raise RuntimeError(
                f"Unable to compute pairwise accuracy for {focal_method} vs {comparison_method}"
            )
        chi_square, p_value = _mcnemar_stats(
            focal_only=focal_only_correct,
            comparison_only=comparison_only_correct,
        )

        rows.append(
            PairwiseSummaryRow(
                focal_method=focal_method,
                focal_label=method_label(focal_method),
                comparison_method=comparison_method,
                comparison_label=method_label(comparison_method),
                pair_rounds=len(focal_scores),
                focal_accuracy=float(focal_accuracy),
                comparison_accuracy=float(comparison_accuracy),
                accuracy_delta=float(focal_accuracy - comparison_accuracy),
                both_correct=both_correct,
                focal_only_correct=focal_only_correct,
                comparison_only_correct=comparison_only_correct,
                both_wrong=both_wrong,
                focal_wins=focal_wins,
                focal_losses=focal_losses,
                ties=ties,
                discordant_rounds=focal_only_correct + comparison_only_correct,
                mcnemar_chi2_cc=chi_square,
                mcnemar_p_value=p_value,
            )
        )
    return rows


def build_per_user_accuracy_rows(
    *,
    records: Sequence[ScoreRecord],
    focal_method: str,
    comparison_methods: Sequence[str],
) -> List[PerUserAccuracyRow]:
    accumulators: dict[str, UserAccumulator] = {}

    for record in records:
        accumulator = accumulators.setdefault(record.user_id, UserAccumulator())
        accumulator.rounds += 1
        accumulator.max_round_for_user = max(
            accumulator.max_round_for_user, record.round_for_user
        )

        for method_name, payload in record.methods.items():
            accumulator.method_totals[method_name] += payload.score
            accumulator.method_counts[method_name] += 1

        focal_payload = record.methods.get(focal_method)
        if focal_payload is None:
            continue

        for comparison_method in comparison_methods:
            comparison_payload = record.methods.get(comparison_method)
            if comparison_payload is None:
                continue

            counts = accumulator.pairwise_counts[comparison_method]
            if focal_payload.score > comparison_payload.score:
                counts["wins"] += 1
            elif focal_payload.score < comparison_payload.score:
                counts["losses"] += 1
            else:
                counts["ties"] += 1

    rows: List[PerUserAccuracyRow] = []
    for user_id, accumulator in accumulators.items():
        def average_for(method_name: str) -> Optional[float]:
            total = accumulator.method_totals.get(method_name)
            count = accumulator.method_counts.get(method_name)
            if total is None or count is None or count == 0:
                return None
            return total / count

        random_score = average_for("random_baseline")
        gemini_score = average_for("gemini_baseline")
        persistent_score = average_for("persistent_adapter")
        agent_score = average_for("llm_agent")
        non_random_values = [
            score
            for score in (gemini_score, persistent_score, agent_score)
            if score is not None
        ]

        rows.append(
            PerUserAccuracyRow(
                user_id=user_id,
                display_user=short_user_label(user_id),
                rounds=accumulator.rounds,
                max_round_for_user=accumulator.max_round_for_user,
                random_baseline_score=random_score,
                gemini_baseline_score=gemini_score,
                persistent_adapter_score=persistent_score,
                llm_agent_score=agent_score,
                avg_score_non_random_methods=_mean(non_random_values),
                persistent_minus_gemini=(
                    None
                    if persistent_score is None or gemini_score is None
                    else persistent_score - gemini_score
                ),
                persistent_minus_llm_agent=(
                    None
                    if persistent_score is None or agent_score is None
                    else persistent_score - agent_score
                ),
                persistent_wins_vs_gemini=accumulator.pairwise_counts["gemini_baseline"][
                    "wins"
                ],
                persistent_losses_vs_gemini=accumulator.pairwise_counts[
                    "gemini_baseline"
                ]["losses"],
                persistent_ties_vs_gemini=accumulator.pairwise_counts["gemini_baseline"][
                    "ties"
                ],
                persistent_wins_vs_llm_agent=accumulator.pairwise_counts["llm_agent"][
                    "wins"
                ],
                persistent_losses_vs_llm_agent=accumulator.pairwise_counts["llm_agent"][
                    "losses"
                ],
                persistent_ties_vs_llm_agent=accumulator.pairwise_counts["llm_agent"][
                    "ties"
                ],
            )
        )

    rows.sort(
        key=lambda row: (
            row.persistent_minus_gemini is None,
            -(row.persistent_minus_gemini or -999.0),
            -row.rounds,
            row.user_id,
        )
    )
    return rows


def build_round_bin_accuracy_rows(
    *,
    records: Sequence[ScoreRecord],
    round_bin_size: int,
) -> List[RoundBinAccuracyRow]:
    method_order = discovered_methods(records)
    method_index = {name: index for index, name in enumerate(method_order)}
    bucket_totals: dict[tuple[int, str], float] = defaultdict(float)
    bucket_counts: dict[tuple[int, str], int] = defaultdict(int)
    bucket_users: dict[tuple[int, str], set[str]] = defaultdict(set)

    for record in records:
        bin_start = ((record.round_for_user - 1) // round_bin_size) * round_bin_size + 1
        for method_name, payload in record.methods.items():
            key = (bin_start, method_name)
            bucket_totals[key] += payload.score
            bucket_counts[key] += 1
            bucket_users[key].add(record.user_id)

    rows: List[RoundBinAccuracyRow] = []
    for method_name in method_order:
        method_keys = sorted(
            key
            for key in bucket_counts
            if key[1] == method_name
        )
        for bin_start, _ in method_keys:
            key = (bin_start, method_name)
            count = bucket_counts[key]
            if count <= 0:
                continue
            bin_end = bin_start + round_bin_size - 1
            rows.append(
                RoundBinAccuracyRow(
                    round_bin_start=bin_start,
                    round_bin_end=bin_end,
                    round_bin_label=f"{bin_start}-{bin_end}",
                    method=method_name,
                    method_label=method_label(method_name),
                    rounds=count,
                    user_count=len(bucket_users[key]),
                    mean_score=bucket_totals[key] / count,
                )
            )

    rows.sort(key=lambda row: (row.round_bin_start, method_index.get(row.method, 999)))
    return rows


def memory_active(compactor: CompactorState) -> bool:
    return any(
        (
            compactor.bets_memory_chars > 0,
            compactor.comments_memory_chars > 0,
            compactor.safe_bets_buffer_count > 0,
            compactor.safe_comments_buffer_count > 0,
        )
    )


def memory_split_definitions() -> tuple[MemorySplitDefinition, ...]:
    return (
        MemorySplitDefinition(
            name="overall",
            label="All rounds",
            predicate=lambda _: True,
        ),
        MemorySplitDefinition(
            name="memory_inactive",
            label="Memory inactive",
            predicate=lambda state: not memory_active(state),
        ),
        MemorySplitDefinition(
            name="memory_active",
            label="Memory active",
            predicate=memory_active,
        ),
        MemorySplitDefinition(
            name="bets_memory_chars_zero",
            label="Bet memory chars = 0",
            predicate=lambda state: state.bets_memory_chars == 0,
        ),
        MemorySplitDefinition(
            name="bets_memory_chars_positive",
            label="Bet memory chars > 0",
            predicate=lambda state: state.bets_memory_chars > 0,
        ),
        MemorySplitDefinition(
            name="comments_memory_chars_zero",
            label="Comment memory chars = 0",
            predicate=lambda state: state.comments_memory_chars == 0,
        ),
        MemorySplitDefinition(
            name="comments_memory_chars_positive",
            label="Comment memory chars > 0",
            predicate=lambda state: state.comments_memory_chars > 0,
        ),
        MemorySplitDefinition(
            name="safe_bets_buffer_count_zero",
            label="Safe bet buffer = 0",
            predicate=lambda state: state.safe_bets_buffer_count == 0,
        ),
        MemorySplitDefinition(
            name="safe_bets_buffer_count_positive",
            label="Safe bet buffer > 0",
            predicate=lambda state: state.safe_bets_buffer_count > 0,
        ),
        MemorySplitDefinition(
            name="safe_comments_buffer_count_zero",
            label="Safe comment buffer = 0",
            predicate=lambda state: state.safe_comments_buffer_count == 0,
        ),
        MemorySplitDefinition(
            name="safe_comments_buffer_count_positive",
            label="Safe comment buffer > 0",
            predicate=lambda state: state.safe_comments_buffer_count > 0,
        ),
    )


def build_memory_split_rows(records: Sequence[ScoreRecord]) -> List[MemorySplitRow]:
    splits = memory_split_definitions()
    split_index = {split.name: index for index, split in enumerate(splits)}
    method_order = discovered_methods(records)
    method_index = {name: index for index, name in enumerate(method_order)}
    bucket_totals: dict[tuple[str, str], float] = defaultdict(float)
    bucket_counts: dict[tuple[str, str], int] = defaultdict(int)

    for record in records:
        for split in splits:
            if not split.predicate(record.compactor):
                continue
            for method_name, payload in record.methods.items():
                key = (split.name, method_name)
                bucket_totals[key] += payload.score
                bucket_counts[key] += 1

    split_lookup = {split.name: split for split in splits}
    rows: List[MemorySplitRow] = []
    for split in splits:
        for method_name in method_order:
            key = (split.name, method_name)
            count = bucket_counts.get(key, 0)
            if count <= 0:
                continue
            rows.append(
                MemorySplitRow(
                    split_name=split.name,
                    split_label=split_lookup[split.name].label,
                    method=method_name,
                    method_label=method_label(method_name),
                    rounds=count,
                    mean_score=bucket_totals[key] / count,
                )
            )

    rows.sort(
        key=lambda row: (
            split_index.get(row.split_name, 999),
            method_index.get(row.method, 999),
        )
    )
    return rows


def copy_manifest_if_present(scores_path: Path, output_dir: Path) -> None:
    manifest_path = scores_path.parent / "manifest.json"
    if not manifest_path.exists():
        return
    destination = output_dir / "manifest.json"
    destination.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")


def plot_round_bin_accuracy(
    *,
    rows: Sequence[RoundBinAccuracyRow],
    path: Path,
) -> None:
    if not rows:
        raise RuntimeError("No round-bin rows available for plotting.")
    plt = _load_pyplot()
    figure, axis = plt.subplots(figsize=(12, 6))

    rows_by_method: dict[str, List[RoundBinAccuracyRow]] = defaultdict(list)
    for row in rows:
        rows_by_method[row.method].append(row)

    for method_name in ordered_method_names(row.method for row in rows):
        method_rows = sorted(rows_by_method.get(method_name, []), key=lambda row: row.round_bin_start)
        if not method_rows:
            continue
        x_values = [row.round_bin_start for row in method_rows]
        y_values = [row.mean_score for row in method_rows]
        axis.plot(
            x_values,
            y_values,
            marker="o",
            linewidth=2.0,
            label=method_label(method_name),
            color=METHOD_COLORS.get(method_name),
        )

    axis.set_xlabel("Round for user (bin start)")
    axis.set_ylabel("Mean score")
    axis.set_title("Persistent Experiment Accuracy by Round Bin")
    axis.set_ylim(0.0, 1.0)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_user_delta(
    *,
    rows: Sequence[PerUserAccuracyRow],
    path: Path,
    delta_field: str,
    title: str,
) -> None:
    plot_rows = [
        row
        for row in rows
        if getattr(row, delta_field) is not None
    ]
    if not plot_rows:
        raise RuntimeError(f"No per-user delta rows available for {delta_field}.")

    plot_rows.sort(key=lambda row: float(getattr(row, delta_field) or 0.0))
    labels = [row.display_user for row in plot_rows]
    deltas = [float(getattr(row, delta_field) or 0.0) for row in plot_rows]
    colors = ["#59A14F" if value >= 0.0 else "#E15759" for value in deltas]

    plt = _load_pyplot()
    figure_height = max(4.0, 0.45 * len(plot_rows))
    figure, axis = plt.subplots(figsize=(10, figure_height))
    axis.barh(labels, deltas, color=colors)
    axis.axvline(0.0, color="#333333", linewidth=1.0)
    axis.set_xlabel("Accuracy delta")
    axis.set_ylabel("User")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def print_summary(
    *,
    method_rows: Sequence[OverallMethodRow],
    pairwise_rows: Sequence[PairwiseSummaryRow],
    per_user_rows: Sequence[PerUserAccuracyRow],
    output_dir: Path,
) -> None:
    total_rounds = method_rows[0].rounds if method_rows else 0
    print(
        f"Analyzed {total_rounds} score rows across {len(per_user_rows)} users."
    )
    if pairwise_rows:
        print("Pairwise focal-method summary:")
        for row in pairwise_rows:
            print(
                f"- {row.focal_label} vs {row.comparison_label}: "
                f"delta={row.accuracy_delta:.4f}, "
                f"focal_only={row.focal_only_correct}, "
                f"comparison_only={row.comparison_only_correct}, "
                f"p={row.mcnemar_p_value:.4g}"
            )

    best_vs_gemini = next(
        (row for row in per_user_rows if row.persistent_minus_gemini is not None),
        None,
    )
    worst_vs_gemini = next(
        (
            row
            for row in reversed(per_user_rows)
            if row.persistent_minus_gemini is not None
        ),
        None,
    )
    if best_vs_gemini is not None and worst_vs_gemini is not None:
        print(
            "Best persistent-vs-Gemini user:",
            best_vs_gemini.user_id,
            f"{best_vs_gemini.persistent_minus_gemini:.4f}",
        )
        print(
            "Worst persistent-vs-Gemini user:",
            worst_vs_gemini.user_id,
            f"{worst_vs_gemini.persistent_minus_gemini:.4f}",
        )
    print(f"Wrote outputs to {output_dir}")


def main() -> None:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(
        config.scores_path,
        excluded_user_ids=config.exclude_user_ids,
    )
    validate_requested_methods(
        records=records,
        focal_method=config.focal_method,
        comparison_methods=config.comparison_methods,
    )

    method_rows = build_method_summary_rows(records)
    pairwise_rows = build_pairwise_summary_rows(
        records=records,
        focal_method=config.focal_method,
        comparison_methods=config.comparison_methods,
    )
    per_user_rows = build_per_user_accuracy_rows(
        records=records,
        focal_method=config.focal_method,
        comparison_methods=config.comparison_methods,
    )
    round_bin_rows = build_round_bin_accuracy_rows(
        records=records,
        round_bin_size=config.round_bin_size,
    )
    memory_rows = build_memory_split_rows(records)

    copy_manifest_if_present(config.scores_path, config.output_dir)

    write_csv(config.output_dir / "persistent_method_summary.csv", method_rows)
    write_csv(config.output_dir / "persistent_pairwise_summary.csv", pairwise_rows)
    write_csv(config.output_dir / "persistent_user_accuracy.csv", per_user_rows)
    write_csv(config.output_dir / "persistent_round_bin_accuracy.csv", round_bin_rows)
    write_csv(config.output_dir / "persistent_memory_split.csv", memory_rows)

    if config.render_plots:
        try:
            plot_round_bin_accuracy(
                rows=round_bin_rows,
                path=config.output_dir / "persistent_round_bin_accuracy.png",
            )
            plot_user_delta(
                rows=per_user_rows,
                path=config.output_dir / "persistent_user_delta_vs_gemini_baseline.png",
                delta_field="persistent_minus_gemini",
                title="Persistent Adapter Delta vs Gemini Baseline",
            )
            plot_user_delta(
                rows=per_user_rows,
                path=config.output_dir / "persistent_user_delta_vs_llm_agent.png",
                delta_field="persistent_minus_llm_agent",
                title="Persistent Adapter Delta vs Agent",
            )
        except PlottingUnavailableError as exc:
            print(f"Skipping PNG outputs: {exc}")

    print_summary(
        method_rows=method_rows,
        pairwise_rows=pairwise_rows,
        per_user_rows=per_user_rows,
        output_dir=config.output_dir,
    )


if __name__ == "__main__":
    main()
