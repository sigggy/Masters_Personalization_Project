"""Shared utilities for experiment data summarization and plotting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import csv
import json
import math
import os
import shutil
from collections import defaultdict

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

DATA_ROOT = Path(__file__).resolve().parent
RUN_FOLDER_SUFFIX = "_data"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    try:
        return here.parents[2]
    except IndexError:
        return here.parent


def read_jsonl(path: Path) -> Iterable[Mapping[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")
    with path.open("r", encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            text_line = raw_line.strip()
            if not text_line:
                continue
            try:
                yield json.loads(text_line)
            except json.JSONDecodeError as exc:  # pragma: no cover
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc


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
        score = method_score(record, self.method_name)
        if score is None:
            if not self.use_score_fallback:
                return
            score = score_value(record.get("score"))

        self.total_bets += 1
        self.total_correct += score

        user_id = record.get("user_id")
        user_str = str(user_id) if user_id is not None else None
        if user_str:
            self.user_ids.add(user_str)

        round_idx = round_index(record.get("round_for_user"))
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


def score_value(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def method_score(record: Mapping[str, Any], method_name: str) -> Optional[float]:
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


def round_index(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def ratio(numerator: float, denominator: int) -> Optional[float]:
    if not denominator:
        return None
    return numerator / denominator


def method_column_name(method_name: str) -> str:
    cleaned = str(method_name).strip() if method_name is not None else "unknown_method"
    if not cleaned:
        cleaned = "unknown_method"
    cleaned = cleaned.replace(" ", "_")
    return f"{cleaned}_avg_score"


def summarize_method(path: Path, *, method_name: str, use_score_fallback: bool = False) -> MethodSummary:
    summary = MethodSummary(method_name=method_name, use_score_fallback=use_score_fallback)
    for record in read_jsonl(path):
        summary.register(record)
    return summary


def summarize_random_baseline_from_scores(path: Path) -> RandomBaselineSummary:
    summary = RandomBaselineSummary()
    for record in read_jsonl(path):
        round_idx = round_index(record.get("round_for_user"))
        score = method_score(record, "random_baseline")
        summary.register(score=score, round_idx=round_idx)
    return summary


def summarize_random_baseline_file(path: Path) -> RandomBaselineSummary:
    summary = RandomBaselineSummary()
    for record in read_jsonl(path):
        round_idx = round_index(record.get("round_for_user"))
        score = score_value(record.get("score"))
        summary.register(score=score, round_idx=round_idx)
    return summary


def discover_method_names(path: Path) -> List[str]:
    discovered: Dict[str, None] = {}
    for record in read_jsonl(path):
        methods = record.get("methods")
        if not isinstance(methods, Mapping):
            continue
        for name in methods.keys():
            if isinstance(name, str) and name not in discovered:
                discovered[name] = None
    return list(discovered.keys())


def prepare_output_dir(experiment: str, run_name: str) -> Path:
    base = DATA_ROOT / experiment / "data"
    base.mkdir(parents=True, exist_ok=True)
    destination = base / f"{run_name}{RUN_FOLDER_SUFFIX}"
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def copy_manifest(log_dir: Path, destination: Path) -> None:
    manifest_path = log_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {log_dir}")
    shutil.copy2(manifest_path, destination / "manifest.json")


def load_postgres_uri() -> Optional[str]:
    dotenv_path = DATA_ROOT / ".env"
    load_dotenv(dotenv_path=dotenv_path, override=False)
    return os.environ.get("POSTGRES_URI")


def fetch_comment_counts(postgres_uri: Optional[str]) -> Dict[str, int]:
    if not postgres_uri:
        return {}
    try:
        engine: Engine = create_engine(postgres_uri)
    except Exception as exc:  # pragma: no cover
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
    except SQLAlchemyError as exc:  # pragma: no cover
        print(f"Failed to fetch comment counts: {exc}")
    finally:
        engine.dispose()
    return counts


def per_user_accuracy_rows(summary: MethodSummary, comment_counts: Mapping[str, int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user_id, total in summary.per_user_totals.items():
        rounds = summary.per_user_counts.get(user_id, 0)
        accuracy = ratio(total, rounds) if rounds else None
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


def per_user_method_points(
    method_summaries: Mapping[str, MethodSummary],
    *,
    include_methods: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    def method_rows(summary: MethodSummary, label: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for user_id, total in summary.per_user_totals.items():
            rounds = summary.per_user_counts.get(user_id, 0)
            accuracy = ratio(total, rounds) if rounds else None
            rows.append(
                {
                    "user_id": user_id,
                    "method": label,
                    "rounds": rounds,
                    "accuracy": accuracy,
                }
            )
        return rows

    rows: List[Dict[str, Any]] = []
    for name, summary in method_summaries.items():
        if include_methods and name not in include_methods:
            continue
        rows.extend(method_rows(summary, name))
    return [row for row in rows if row.get("accuracy") is not None]


def round_rows(
    primary: MethodSummary,
    method_summaries: Mapping[str, MethodSummary],
    random_baseline: RandomBaselineSummary,
    *,
    method_order: Optional[Sequence[str]] = None,
    include_random_baseline: bool = True,
) -> List[Dict[str, Any]]:
    total_users = len(primary.user_ids)
    if total_users == 0:
        return []
    threshold = math.floor(total_users * 0.5) + 1

    if method_order is None:
        method_order = [
            name for name, summary in method_summaries.items() if summary.total_bets > 0
        ]
    if include_random_baseline and random_baseline.total_rounds and "random_baseline" not in method_order:
        method_order = list(method_order) + ["random_baseline"]

    rows: List[Dict[str, Any]] = []
    for round_idx in sorted(primary.round_counts.keys()):
        participants = len(primary.round_users.get(round_idx, set()))
        if participants < threshold:
            continue

        row: Dict[str, Any] = {
            "round": round_idx,
            "participants": participants,
            "participant_threshold": threshold,
        }
        for method_name in method_order:
            if method_name == "random_baseline":
                total = random_baseline.round_totals.get(round_idx, 0.0)
                count = random_baseline.round_counts.get(round_idx, 0)
                avg = ratio(total, count)
            else:
                summary = method_summaries.get(method_name)
                if summary is None:
                    avg = None
                else:
                    total = summary.round_totals.get(round_idx, 0.0)
                    count = summary.round_counts.get(round_idx, 0)
                    avg = ratio(total, count)
            row[method_column_name(method_name)] = avg

        rows.append(row)
    return rows


def write_metrics(
    destination: Path,
    *,
    run_name: str,
    log_dir: Path,
    rag: MethodSummary,
    llm_baseline: MethodSummary,
    random_baseline: RandomBaselineSummary,
    per_user_accuracy_rows: Sequence[Mapping[str, Any]],
    extra_method_summaries: Optional[Mapping[str, MethodSummary]] = None,
) -> None:
    methods_payload: Dict[str, Any] = {
        "rag": {
            "rounds": rag.total_bets,
            "correct_predictions": rag.total_correct,
            "accuracy": ratio(rag.total_correct, rag.total_bets),
        },
        "llm_baseline": {
            "rounds": llm_baseline.total_bets,
            "correct_predictions": llm_baseline.total_correct,
            "accuracy": ratio(llm_baseline.total_correct, llm_baseline.total_bets),
        },
        "random_baseline": {
            "rounds": random_baseline.total_rounds,
            "correct_predictions": random_baseline.total_correct,
            "accuracy": ratio(
                random_baseline.total_correct, random_baseline.total_rounds
            ),
        },
    }
    if extra_method_summaries:
        skip_names = {rag.method_name, llm_baseline.method_name, "random_baseline"}
        for name, summary in extra_method_summaries.items():
            if name in skip_names:
                continue
            methods_payload[name] = {
                "rounds": summary.total_bets,
                "correct_predictions": summary.total_correct,
                "accuracy": ratio(summary.total_correct, summary.total_bets),
            }

    payload: Dict[str, Any] = {
        "run_name": run_name,
        "log_dir": str(log_dir),
        "user_count": len(rag.user_ids),
        "total_bets": rag.total_bets,
        "methods": methods_payload,
        "per_user_accuracy": list(per_user_accuracy_rows),
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
