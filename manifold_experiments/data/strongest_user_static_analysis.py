"""One-off strongest-user static analysis for persistent_experiment metrics.

This script joins persistent-experiment per-user scores from ``metrics.json``
with user-level summary features from the local Postgres instance.

The primary ranking target is ``avg_score_non_random_methods`` so the main
analysis excludes the random baseline from the headline average.

Outputs:
- ``strongest_user_analysis.csv``: wide per-user table
- ``strongest_user_analysis_table.png``: large rendered score/feature table
- ``strongest_user_analysis_avg_model_table.png``: compact table with only the
  avg-model score column
- ``strongest_user_feature_correlations.csv``: feature correlations against
  average score columns
- ``strongest_user_difficulty_overview.csv``: spread of per-user average
  accuracy across all methods
- ``strongest_user_method_consistency.csv``: pairwise method correlations
  across users
- ``strongest_user_regression_summary.csv``: small ridge-regression coefficients
  and fit metrics for each score target
- ``strongest_user_regression_predictions.csv``: actual vs predicted per-user
  regression rows
- ``strongest_user_regression_importance_<target>.png``: standardized
  coefficient importance plot for each regression target
- ``strongest_user_regression_fit_<target>.png``: predicted-vs-actual scatter
  for each regression target
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

try:
    import psycopg  # type: ignore[import-not-found]
    from psycopg.rows import dict_row  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    psycopg = None
    dict_row = None

try:
    import psycopg2  # type: ignore[import-not-found]
    from psycopg2.extras import RealDictCursor  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    psycopg2 = None
    RealDictCursor = None

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "sn-personalization-matplotlib"),
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_PATH = (
    REPO_ROOT
    / "manifold_experiments"
    / "persistent_experiment"
    / "logs"
    / "persistent-experiment"
    / "metrics.json"
)
DISPLAY_COLUMNS: tuple[str, ...] = (
    "rank_by_avg_score",
    "display_user",
    "avg_score_all_methods",
    "avg_score_non_random_methods",
    "random_baseline_score",
    "gemini_baseline_score",
    "persistent_adapter_score",
    "llm_agent_score",
    "comment_count",
    "total_bets",
    "binary_bets",
    "multiple_choice_bets",
    "number_bets",
    "stonk_bets",
    "pseudo_numeric_bets",
    "cumulative_answer_choices",
    "missing_answer_choice_bets",
    "unique_contracts_bet_on",
)
AVG_MODEL_ONLY_DISPLAY_COLUMNS: tuple[str, ...] = (
    "rank_by_avg_score",
    "display_user",
    "avg_score_non_random_methods",
    "comment_count",
    "total_bets",
    "binary_bets",
    "multiple_choice_bets",
    "number_bets",
    "stonk_bets",
    "pseudo_numeric_bets",
    "cumulative_answer_choices",
    "missing_answer_choice_bets",
    "unique_contracts_bet_on",
)
DISPLAY_HEADERS: Dict[str, str] = {
    "rank_by_avg_score": "Rank (Avg model)",
    "display_user": "User",
    "avg_score_all_methods": "Avg all",
    "avg_score_non_random_methods": "Avg model",
    "random_baseline_score": "Random",
    "gemini_baseline_score": "Gemini",
    "persistent_adapter_score": "Persist",
    "llm_agent_score": "Agent",
    "comment_count": "Comments",
    "total_bets": "Total bets",
    "binary_bets": "Binary",
    "multiple_choice_bets": "MC",
    "number_bets": "Number",
    "stonk_bets": "Stonk",
    "pseudo_numeric_bets": "Pseudo",
    "cumulative_answer_choices": "Cum choices",
    "missing_answer_choice_bets": "Missing choices",
    "unique_contracts_bet_on": "Unique ctrs",
}
TARGET_LABELS: Dict[str, str] = {
    "avg_score_all_methods": "Avg all",
    "avg_score_non_random_methods": "Avg model",
}
METHOD_SCORE_FIELDS: tuple[tuple[str, str], ...] = (
    ("random_baseline", "random_baseline_score"),
    ("gemini_baseline", "gemini_baseline_score"),
    ("persistent_adapter", "persistent_adapter_score"),
    ("llm_agent", "llm_agent_score"),
)
METHOD_LABELS: Dict[str, str] = {
    "random_baseline": "Random baseline",
    "gemini_baseline": "Gemini baseline",
    "persistent_adapter": "Persistent adapter",
    "llm_agent": "Agent",
}
CORRELATION_FEATURES: tuple[str, ...] = (
    "comment_count",
    "total_bets",
    "binary_bets",
    "multiple_choice_bets",
    "number_bets",
    "stonk_bets",
    "pseudo_numeric_bets",
    "cumulative_answer_choices",
    "missing_answer_choice_bets",
    "unique_contracts_bet_on",
    "binary_bet_share",
    "multiple_choice_bet_share",
    "number_bet_share",
    "stonk_bet_share",
    "pseudo_numeric_bet_share",
    "avg_answer_choices_per_bet",
    "comment_per_bet",
    "unique_contract_share",
    "account_age_days",
)
REGRESSION_TARGETS: tuple[str, ...] = (
    "avg_score_all_methods",
    "avg_score_non_random_methods",
)
EXCLUDED_USER_IDS: frozenset[str] = frozenset(
    {
        # Excluded from this one-off table because the user should not be
        # compared in the persistent-adapter analysis.
        "gIQ6gmJBOacQH0JkEUDGXVCKMXu2",
    }
)
SQL = """
WITH answer_counts AS (
    SELECT
        contract_id,
        COUNT(*)::int AS answer_count
    FROM contract_answers
    GROUP BY contract_id
),
bet_stats AS (
    SELECT
        su.user_id,
        COUNT(b.id)::int AS total_bets,
        COUNT(*) FILTER (WHERE c.outcome_type = 'BINARY')::int AS binary_bets,
        COUNT(*) FILTER (WHERE c.outcome_type = 'MULTIPLE_CHOICE')::int AS multiple_choice_bets,
        COUNT(*) FILTER (WHERE c.outcome_type = 'NUMBER')::int AS number_bets,
        COUNT(*) FILTER (WHERE c.outcome_type = 'STONK')::int AS stonk_bets,
        COUNT(*) FILTER (WHERE c.outcome_type = 'PSEUDO_NUMERIC')::int AS pseudo_numeric_bets,
        COUNT(DISTINCT b.contract_id)::int AS unique_contracts_bet_on,
        COALESCE(
            SUM(
                CASE
                    WHEN c.outcome_type = 'BINARY' THEN 2
                    WHEN COALESCE(ac.answer_count, 0) > 0 THEN ac.answer_count
                    ELSE 0
                END
            ),
            0
        )::int AS cumulative_answer_choices,
        COUNT(*) FILTER (
            WHERE c.outcome_type <> 'BINARY'
              AND COALESCE(ac.answer_count, 0) = 0
        )::int AS missing_answer_choice_bets
    FROM strongest_users su
    LEFT JOIN bets_clean b
        ON b.user_id = su.user_id
    LEFT JOIN contracts_clean c
        ON c.id = b.contract_id
    LEFT JOIN answer_counts ac
        ON ac.contract_id = b.contract_id
    GROUP BY su.user_id
),
comment_stats AS (
    SELECT
        su.user_id,
        COUNT(c.id)::int AS comment_count
    FROM strongest_users su
    LEFT JOIN comments_clean c
        ON c.user_id = su.user_id
    GROUP BY su.user_id
)
SELECT
    su.user_id,
    u.username,
    u.name,
    u.created_time,
    COALESCE(cs.comment_count, 0)::int AS comment_count,
    COALESCE(bs.total_bets, 0)::int AS total_bets,
    COALESCE(bs.binary_bets, 0)::int AS binary_bets,
    COALESCE(bs.multiple_choice_bets, 0)::int AS multiple_choice_bets,
    COALESCE(bs.number_bets, 0)::int AS number_bets,
    COALESCE(bs.stonk_bets, 0)::int AS stonk_bets,
    COALESCE(bs.pseudo_numeric_bets, 0)::int AS pseudo_numeric_bets,
    COALESCE(bs.cumulative_answer_choices, 0)::int AS cumulative_answer_choices,
    COALESCE(bs.missing_answer_choice_bets, 0)::int AS missing_answer_choice_bets,
    COALESCE(bs.unique_contracts_bet_on, 0)::int AS unique_contracts_bet_on
FROM strongest_users su
JOIN users_clean u
    ON u.id = su.user_id
LEFT JOIN comment_stats cs
    ON cs.user_id = su.user_id
LEFT JOIN bet_stats bs
    ON bs.user_id = su.user_id
ORDER BY su.bet_count DESC, su.comment_count DESC, su.user_id ASC;
"""


class DbConfig(BaseModel):
    """Single source of truth for local Postgres connection settings."""

    host: str = "localhost"
    port: int = 5433
    dbname: str = "testdb"
    user: str = "postgres"
    password: str = "postgres"


class AnalysisConfig(BaseModel):
    """Runtime config for the one-off strongest-user analysis."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    metrics_path: Path = DEFAULT_METRICS_PATH
    output_dir: Path
    db: DbConfig = Field(default_factory=DbConfig)
    regression_feature_count: int = 4
    regression_feature_corr_threshold: float = 0.8
    ridge_alpha: float = 1.0


class PerUserMetric(BaseModel):
    """Per-user score payload from persistent-experiment metrics.json."""

    model_config = ConfigDict(extra="ignore")

    user_id: str
    scores: Dict[str, float]


class MetricsPayload(BaseModel):
    """Subset of metrics.json needed for this analysis."""

    model_config = ConfigDict(extra="ignore")

    per_user_accuracy: List[PerUserMetric]


class UserDbRow(BaseModel):
    """Per-user DB feature row for the strongest-user cohort."""

    user_id: str
    username: str
    name: str
    created_time: datetime
    comment_count: int
    total_bets: int
    binary_bets: int
    multiple_choice_bets: int
    number_bets: int
    stonk_bets: int
    pseudo_numeric_bets: int
    cumulative_answer_choices: int
    missing_answer_choice_bets: int
    unique_contracts_bet_on: int


class UserAnalysisRow(BaseModel):
    """Final wide output row used for CSV, PNG, and correlation analysis."""

    user_id: str
    username: str
    name: str
    display_user: str
    created_time: datetime
    account_age_days: int
    comment_count: int
    total_bets: int
    binary_bets: int
    multiple_choice_bets: int
    number_bets: int
    stonk_bets: int
    pseudo_numeric_bets: int
    cumulative_answer_choices: int
    missing_answer_choice_bets: int
    unique_contracts_bet_on: int
    random_baseline_score: Optional[float] = None
    gemini_baseline_score: Optional[float] = None
    persistent_adapter_score: Optional[float] = None
    llm_agent_score: Optional[float] = None
    avg_score_all_methods: Optional[float] = None
    avg_score_non_random_methods: Optional[float] = None
    score_lift_over_random: Optional[float] = None
    binary_bet_share: Optional[float] = None
    multiple_choice_bet_share: Optional[float] = None
    number_bet_share: Optional[float] = None
    stonk_bet_share: Optional[float] = None
    pseudo_numeric_bet_share: Optional[float] = None
    avg_answer_choices_per_bet: Optional[float] = None
    comment_per_bet: Optional[float] = None
    unique_contract_share: Optional[float] = None
    rank_by_avg_score: int = 0


class RegressionSummaryRow(BaseModel):
    """Coefficient-level summary for a single regression target."""

    target: str
    n_users: int
    n_features: int
    matrix_rank: int
    intercept: float
    r_squared: float
    adjusted_r_squared: Optional[float] = None
    rmse: float
    feature_rank: int
    feature: str
    pearson_correlation: Optional[float] = None
    coefficient: float
    standardized_coefficient: Optional[float] = None


class RegressionPredictionRow(BaseModel):
    """Per-user actual vs predicted regression output."""

    target: str
    user_id: str
    display_user: str
    actual: float
    predicted: float
    residual: float


class DifficultyOverviewRow(BaseModel):
    """Summary stats showing the spread of average per-user accuracy."""

    n_users: int
    min_avg_score: float
    max_avg_score: float
    range_avg_score: float
    std_avg_score: Optional[float] = None


class MethodConsistencyRow(BaseModel):
    """Method-to-method correlation matrix row across users."""

    method: str
    random_baseline: Optional[float] = None
    gemini_baseline: Optional[float] = None
    persistent_adapter: Optional[float] = None
    llm_agent: Optional[float] = None


def parse_args() -> AnalysisConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Join persistent_experiment metrics.json with strongest-user DB features "
            "and render a wide CSV plus large PNG table."
        )
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Path to persistent_experiment metrics.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for the CSV, PNG table, and correlation output.",
    )
    parser.add_argument("--db-host", default="localhost")
    parser.add_argument("--db-port", type=int, default=5433)
    parser.add_argument("--db-name", default="testdb")
    parser.add_argument("--db-user", default="postgres")
    parser.add_argument("--db-password", default="postgres")
    parser.add_argument(
        "--regression-feature-count",
        type=int,
        default=4,
        help="Maximum number of non-redundant features to include in each regression.",
    )
    parser.add_argument(
        "--regression-feature-corr-threshold",
        type=float,
        default=0.8,
        help="Skip a candidate feature when its absolute correlation with an already selected feature exceeds this threshold.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=1.0,
        help="Ridge regularization strength for the regression step.",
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
            / f"{args.metrics_path.parent.name}_strongest_user_analysis"
        )

    return AnalysisConfig.model_validate(
        {
            "metrics_path": args.metrics_path,
            "output_dir": output_dir,
            "db": {
                "host": args.db_host,
                "port": args.db_port,
                "dbname": args.db_name,
                "user": args.db_user,
                "password": args.db_password,
            },
            "regression_feature_count": args.regression_feature_count,
            "regression_feature_corr_threshold": args.regression_feature_corr_threshold,
            "ridge_alpha": args.ridge_alpha,
        }
    )


def load_metrics(path: Path) -> MetricsPayload:
    if not path.exists():
        raise FileNotFoundError(f"metrics.json not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in metrics file: {path}") from exc
    try:
        return MetricsPayload.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"metrics.json did not match the expected structure: {exc}") from exc


def _fetch_rows_psycopg3(db: DbConfig) -> List[Dict[str, Any]]:
    if psycopg is None or dict_row is None:  # pragma: no cover
        return []
    with psycopg.connect(
        host=db.host,
        port=db.port,
        dbname=db.dbname,
        user=db.user,
        password=db.password,
        row_factory=dict_row,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(SQL)
            return [dict(row) for row in cur.fetchall()]


def _fetch_rows_psycopg2(db: DbConfig) -> List[Dict[str, Any]]:
    if psycopg2 is None or RealDictCursor is None:  # pragma: no cover
        return []
    with psycopg2.connect(
        host=db.host,
        port=db.port,
        dbname=db.dbname,
        user=db.user,
        password=db.password,
    ) as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(SQL)
            return [dict(row) for row in cur.fetchall()]


def fetch_user_db_rows(db: DbConfig) -> List[UserDbRow]:
    rows: List[Dict[str, Any]]
    if psycopg is not None:
        rows = _fetch_rows_psycopg3(db)
    elif psycopg2 is not None:
        rows = _fetch_rows_psycopg2(db)
    else:  # pragma: no cover
        raise RuntimeError(
            "No supported Postgres driver found. Install psycopg or psycopg2-binary."
        )
    if not rows:
        raise RuntimeError(
            "No rows returned from strongest_users. Check the DB settings and local data."
        )
    return [UserDbRow.model_validate(row) for row in rows]


def _safe_mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    return float(fmean(clean))


def _safe_ratio(numerator: float, denominator: int) -> Optional[float]:
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _short_user_id(user_id: str, width: int = 8) -> str:
    text = user_id.strip()
    if len(text) <= width:
        return text
    return text[:width]


def build_analysis_rows(
    *,
    metrics: MetricsPayload,
    db_rows: Sequence[UserDbRow],
) -> List[UserAnalysisRow]:
    metrics_by_user = {row.user_id: row for row in metrics.per_user_accuracy}
    now_utc = datetime.now(UTC)

    rows: List[UserAnalysisRow] = []
    for db_row in db_rows:
        if db_row.user_id in EXCLUDED_USER_IDS:
            continue
        metric_row = metrics_by_user.get(db_row.user_id)
        scores = metric_row.scores if metric_row is not None else {}

        random_score = scores.get("random_baseline")
        gemini_score = scores.get("gemini_baseline")
        persistent_score = scores.get("persistent_adapter")
        agent_score = scores.get("llm_agent")
        avg_all = _safe_mean(
            (random_score, gemini_score, persistent_score, agent_score)
        )
        avg_non_random = _safe_mean(
            (gemini_score, persistent_score, agent_score)
        )
        score_lift_over_random = None
        if avg_non_random is not None and random_score is not None:
            score_lift_over_random = avg_non_random - random_score

        total_bets = db_row.total_bets
        created_time_utc = db_row.created_time.astimezone(UTC)
        display_user = _short_user_id(db_row.user_id)

        rows.append(
            UserAnalysisRow(
                user_id=db_row.user_id,
                username=db_row.username,
                name=db_row.name,
                display_user=display_user,
                created_time=created_time_utc,
                account_age_days=max((now_utc - created_time_utc).days, 0),
                comment_count=db_row.comment_count,
                total_bets=total_bets,
                binary_bets=db_row.binary_bets,
                multiple_choice_bets=db_row.multiple_choice_bets,
                number_bets=db_row.number_bets,
                stonk_bets=db_row.stonk_bets,
                pseudo_numeric_bets=db_row.pseudo_numeric_bets,
                cumulative_answer_choices=db_row.cumulative_answer_choices,
                missing_answer_choice_bets=db_row.missing_answer_choice_bets,
                unique_contracts_bet_on=db_row.unique_contracts_bet_on,
                random_baseline_score=random_score,
                gemini_baseline_score=gemini_score,
                persistent_adapter_score=persistent_score,
                llm_agent_score=agent_score,
                avg_score_all_methods=avg_all,
                avg_score_non_random_methods=avg_non_random,
                score_lift_over_random=score_lift_over_random,
                binary_bet_share=_safe_ratio(db_row.binary_bets, total_bets),
                multiple_choice_bet_share=_safe_ratio(
                    db_row.multiple_choice_bets, total_bets
                ),
                number_bet_share=_safe_ratio(db_row.number_bets, total_bets),
                stonk_bet_share=_safe_ratio(db_row.stonk_bets, total_bets),
                pseudo_numeric_bet_share=_safe_ratio(
                    db_row.pseudo_numeric_bets, total_bets
                ),
                avg_answer_choices_per_bet=_safe_ratio(
                    db_row.cumulative_answer_choices, total_bets
                ),
                comment_per_bet=_safe_ratio(db_row.comment_count, total_bets),
                unique_contract_share=_safe_ratio(
                    db_row.unique_contracts_bet_on, total_bets
                ),
            )
        )

    rows.sort(
        key=lambda row: (
            row.avg_score_non_random_methods is None,
            -(row.avg_score_non_random_methods or -1.0),
            row.avg_score_all_methods is None,
            -(row.avg_score_all_methods or -1.0),
            row.username.lower(),
            row.user_id,
        )
    )
    for index, row in enumerate(rows, start=1):
        row.rank_by_avg_score = index
    return rows


def write_csv(path: Path, rows: Sequence[UserAnalysisRow]) -> None:
    if not rows:
        raise RuntimeError("No analysis rows were available to write.")
    fieldnames = list(rows[0].model_dump().keys())
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())


def write_model_csv(path: Path, rows: Sequence[BaseModel]) -> None:
    if not rows:
        raise RuntimeError(f"No rows were available to write to {path}.")
    fieldnames = list(rows[0].model_dump().keys())
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())


def _format_cell(column: str, value: Any) -> str:
    if value is None:
        return ""
    if column == "display_user":
        return str(value)
    if isinstance(value, float):
        if "score" in column or column.endswith("_share"):
            return f"{value:.3f}"
        return f"{value:.2f}"
    return str(value)


def _score_cell_color(score: Optional[float], *, strong: bool = False) -> tuple[float, float, float]:
    if score is None:
        return (1.0, 1.0, 1.0)
    clamped = min(max(score, 0.0), 1.0)
    red = 1.0 - (0.55 * clamped)
    green = 0.88 + (0.12 * clamped)
    blue = 0.88 - (0.30 * clamped)
    if strong:
        red = 1.0 - (0.75 * clamped)
        green = 0.84 + (0.16 * clamped)
        blue = 0.84 - (0.42 * clamped)
    return (red, green, blue)


def _target_slug(target: str) -> str:
    cleaned = target.strip().lower().replace(" ", "_")
    return "".join(ch for ch in cleaned if ch.isalnum() or ch == "_")


def _feature_label(feature: str) -> str:
    return DISPLAY_HEADERS.get(feature, feature.replace("_", " ").title())


def render_table(
    path: Path,
    rows: Sequence[UserAnalysisRow],
    *,
    columns: Sequence[str],
    title: str,
) -> None:
    if not rows:
        raise RuntimeError("No analysis rows were available to render.")
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required to render the table PNG.") from exc

    cell_rows = [
        [_format_cell(column, getattr(row, column)) for column in columns]
        for row in rows
    ]
    col_labels = [DISPLAY_HEADERS[column] for column in columns]

    figure_width = max(16.0, len(columns) * 1.28)
    figure_height = max(8.0, len(rows) * 0.48 + 1.8)
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    table = ax.table(
        cellText=cell_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    table.scale(1.0, 1.38)

    score_columns = {
        "avg_score_all_methods",
        "avg_score_non_random_methods",
        "random_baseline_score",
        "gemini_baseline_score",
        "persistent_adapter_score",
        "llm_agent_score",
    }
    strong_score_columns = {
        "avg_score_all_methods",
        "avg_score_non_random_methods",
    }

    for (row_index, col_index), cell in table.get_celld().items():
        if row_index == 0:
            cell.set_facecolor("#1f2933")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.set_edgecolor("#d9dee3")
            continue

        column_name = columns[col_index]
        analysis_row = rows[row_index - 1]
        if column_name in score_columns:
            cell.set_facecolor(
                _score_cell_color(
                    getattr(analysis_row, column_name),
                    strong=column_name in strong_score_columns,
                )
            )
        else:
            cell.set_facecolor("#f7f7f7" if row_index % 2 == 0 else "white")
        cell.set_edgecolor("#d9dee3")

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_regression_importance_plot(
    path: Path,
    summary_rows: Sequence[RegressionSummaryRow],
    *,
    target: str,
) -> None:
    target_rows = [row for row in summary_rows if row.target == target]
    if not target_rows:
        raise RuntimeError(f"No regression summary rows available for {target}.")
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required to render regression plots.") from exc

    target_rows.sort(
        key=lambda row: row.standardized_coefficient or 0.0
    )
    values = [float(row.standardized_coefficient or 0.0) for row in target_rows]
    labels = [_feature_label(row.feature) for row in target_rows]
    colors = ["#E15759" if value < 0.0 else "#4E79A7" for value in values]

    plt.figure(figsize=(8.0, max(4.5, len(target_rows) * 0.55)))
    plt.barh(labels, values, color=colors, alpha=0.92)
    plt.axvline(0.0, color="#333333", linewidth=1.0, alpha=0.8)
    plt.xlabel("Effect on Avg Score (standardized)")
    plt.title(
        f"Feature Importance ({TARGET_LABELS.get(target, target)} Ridge Regression)"
    )
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def render_regression_fit_plot(
    path: Path,
    prediction_rows: Sequence[RegressionPredictionRow],
    *,
    target: str,
) -> None:
    target_rows = [row for row in prediction_rows if row.target == target]
    if not target_rows:
        raise RuntimeError(f"No regression prediction rows available for {target}.")
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required to render regression plots.") from exc

    actual = [row.actual for row in target_rows]
    predicted = [row.predicted for row in target_rows]
    minimum = min(actual + predicted)
    maximum = max(actual + predicted)
    padding = max((maximum - minimum) * 0.06, 0.01)

    plt.figure(figsize=(6.6, 6.0))
    plt.scatter(actual, predicted, color="#4E79A7", alpha=0.9)
    plt.plot(
        [minimum - padding, maximum + padding],
        [minimum - padding, maximum + padding],
        color="#333333",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8,
    )
    plt.xlim(minimum - padding, maximum + padding)
    plt.ylim(minimum - padding, maximum + padding)
    plt.xlabel("Actual Score")
    plt.ylabel("Predicted Score")
    plt.title(f"Model Fit ({TARGET_LABELS.get(target, target)} Ridge)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def _pearson_correlation(x_values: Sequence[float], y_values: Sequence[float]) -> Optional[float]:
    if len(x_values) != len(y_values) or len(x_values) < 2:
        return None
    mean_x = sum(x_values) / len(x_values)
    mean_y = sum(y_values) / len(y_values)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))
    denom_x = math.sqrt(sum((x - mean_x) ** 2 for x in x_values))
    denom_y = math.sqrt(sum((y - mean_y) ** 2 for y in y_values))
    if denom_x == 0.0 or denom_y == 0.0:
        return None
    return numerator / (denom_x * denom_y)


def _safe_adjusted_r_squared(
    *,
    r_squared: float,
    n_users: int,
    n_features: int,
) -> Optional[float]:
    denominator = n_users - n_features - 1
    if denominator <= 0:
        return None
    return 1.0 - ((1.0 - r_squared) * (n_users - 1) / denominator)


def build_correlation_rows(rows: Sequence[UserAnalysisRow]) -> List[Dict[str, Any]]:
    correlation_rows: List[Dict[str, Any]] = []
    targets = ("avg_score_all_methods", "avg_score_non_random_methods")
    for target in targets:
        for feature in CORRELATION_FEATURES:
            x_values: List[float] = []
            y_values: List[float] = []
            for row in rows:
                target_value = getattr(row, target)
                feature_value = getattr(row, feature)
                if target_value is None or feature_value is None:
                    continue
                x_values.append(float(feature_value))
                y_values.append(float(target_value))
            correlation = _pearson_correlation(x_values, y_values)
            correlation_rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "pearson_correlation": correlation,
                    "pair_count": len(x_values),
                }
            )
    correlation_rows.sort(
        key=lambda row: (
            row["target"],
            row["pearson_correlation"] is None,
            -abs(row["pearson_correlation"] or -1.0),
            str(row["feature"]),
        )
        )
    return correlation_rows


def build_difficulty_overview_row(
    rows: Sequence[UserAnalysisRow],
) -> DifficultyOverviewRow:
    avg_scores = [
        float(row.avg_score_non_random_methods)
        for row in rows
        if row.avg_score_non_random_methods is not None
    ]
    if not avg_scores:
        raise RuntimeError(
            "No per-user non-random average scores were available for difficulty summary."
        )
    min_avg_score = min(avg_scores)
    max_avg_score = max(avg_scores)
    return DifficultyOverviewRow(
        n_users=len(avg_scores),
        min_avg_score=min_avg_score,
        max_avg_score=max_avg_score,
        range_avg_score=max_avg_score - min_avg_score,
        std_avg_score=(float(stdev(avg_scores)) if len(avg_scores) > 1 else None),
    )


def _pairwise_method_correlation(
    rows: Sequence[UserAnalysisRow],
    *,
    method_field_left: str,
    method_field_right: str,
) -> Optional[float]:
    left_values: List[float] = []
    right_values: List[float] = []
    for row in rows:
        left_value = getattr(row, method_field_left)
        right_value = getattr(row, method_field_right)
        if left_value is None or right_value is None:
            continue
        left_values.append(float(left_value))
        right_values.append(float(right_value))
    if method_field_left == method_field_right:
        return 1.0 if len(left_values) >= 2 else None
    return _pearson_correlation(left_values, right_values)


def build_method_consistency_rows(
    rows: Sequence[UserAnalysisRow],
) -> List[MethodConsistencyRow]:
    matrix_rows: List[MethodConsistencyRow] = []
    for method_name, method_field in METHOD_SCORE_FIELDS:
        matrix_payload: Dict[str, Any] = {"method": method_name}
        for other_method_name, other_method_field in METHOD_SCORE_FIELDS:
            matrix_payload[other_method_name] = _pairwise_method_correlation(
                rows,
                method_field_left=method_field,
                method_field_right=other_method_field,
            )
        matrix_rows.append(
            MethodConsistencyRow.model_validate(matrix_payload)
        )
    return matrix_rows


def _top_regression_features(
    *,
    analysis_rows: Sequence[UserAnalysisRow],
    correlation_rows: Sequence[Mapping[str, Any]],
    target: str,
    feature_count: int,
    feature_corr_threshold: float,
) -> List[tuple[str, Optional[float]]]:
    target_rows = [
        row
        for row in correlation_rows
        if row.get("target") == target
        and row.get("pearson_correlation") is not None
    ]
    target_rows.sort(
        key=lambda row: (
            -abs(float(row.get("pearson_correlation") or 0.0)),
            str(row.get("feature") or ""),
        )
    )
    selected: List[tuple[str, Optional[float]]] = []
    for row in target_rows:
        feature_name = str(row.get("feature") or "")
        feature_corr = float(row.get("pearson_correlation") or 0.0)
        is_redundant = False
        for selected_feature, _ in selected:
            pair_corr = _feature_pair_correlation(
                analysis_rows=analysis_rows,
                target=target,
                feature_left=feature_name,
                feature_right=selected_feature,
            )
            if pair_corr is not None and abs(pair_corr) > feature_corr_threshold:
                is_redundant = True
                break
        if is_redundant:
            continue
        selected.append((feature_name, feature_corr))
        if len(selected) >= max(1, feature_count):
            break
    if not selected:
        raise RuntimeError(f"No usable regression features were available for {target}.")
    return selected


def _feature_pair_correlation(
    *,
    analysis_rows: Sequence[UserAnalysisRow],
    target: str,
    feature_left: str,
    feature_right: str,
) -> Optional[float]:
    left_values: List[float] = []
    right_values: List[float] = []
    for row in analysis_rows:
        if getattr(row, target) is None:
            continue
        left_value = getattr(row, feature_left)
        right_value = getattr(row, feature_right)
        if left_value is None or right_value is None:
            continue
        left_values.append(float(left_value))
        right_values.append(float(right_value))
    return _pearson_correlation(left_values, right_values)


def build_regression_rows(
    *,
    analysis_rows: Sequence[UserAnalysisRow],
    correlation_rows: Sequence[Mapping[str, Any]],
    feature_count: int,
    feature_corr_threshold: float,
    ridge_alpha: float,
) -> tuple[List[RegressionSummaryRow], List[RegressionPredictionRow]]:
    summary_rows: List[RegressionSummaryRow] = []
    prediction_rows: List[RegressionPredictionRow] = []

    for target in REGRESSION_TARGETS:
        selected_features = _top_regression_features(
            analysis_rows=analysis_rows,
            correlation_rows=correlation_rows,
            target=target,
            feature_count=feature_count,
            feature_corr_threshold=feature_corr_threshold,
        )
        feature_names = [feature for feature, _ in selected_features]
        filtered_rows = [
            row
            for row in analysis_rows
            if getattr(row, target) is not None
            and all(getattr(row, feature) is not None for feature in feature_names)
        ]
        if len(filtered_rows) <= len(feature_names):
            raise RuntimeError(
                f"Not enough rows to fit regression for {target} with {len(feature_names)} features."
            )

        x_matrix = np.asarray(
            [
                [float(getattr(row, feature)) for feature in feature_names]
                for row in filtered_rows
            ],
            dtype=float,
        )
        y_vector = np.asarray(
            [float(getattr(row, target)) for row in filtered_rows],
            dtype=float,
        )
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_matrix)
        model = Ridge(alpha=ridge_alpha)
        model.fit(x_scaled, y_vector)
        coefficients = np.asarray(model.coef_, dtype=float)
        intercept = float(model.intercept_)
        predictions = np.asarray(model.predict(x_scaled), dtype=float)
        residuals = y_vector - predictions
        ss_res = float(np.sum(residuals ** 2))
        centered = y_vector - float(np.mean(y_vector))
        ss_tot = float(np.sum(centered ** 2))
        r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
        rmse = math.sqrt(ss_res / len(filtered_rows))
        adjusted_r_squared = _safe_adjusted_r_squared(
            r_squared=r_squared,
            n_users=len(filtered_rows),
            n_features=len(feature_names),
        )
        matrix_rank = int(np.linalg.matrix_rank(x_scaled))
        standardized_coefficients = [float(value) for value in coefficients]

        for row, predicted, residual in zip(filtered_rows, predictions, residuals):
            prediction_rows.append(
                RegressionPredictionRow(
                    target=target,
                    user_id=row.user_id,
                    display_user=row.display_user,
                    actual=float(getattr(row, target) or 0.0),
                    predicted=float(predicted),
                    residual=float(residual),
                )
            )

        for index, ((feature_name, pearson_correlation), coefficient, standardized) in enumerate(
            zip(selected_features, coefficients, standardized_coefficients),
            start=1,
        ):
            summary_rows.append(
                RegressionSummaryRow(
                    target=target,
                    n_users=len(filtered_rows),
                    n_features=len(feature_names),
                    matrix_rank=matrix_rank,
                    intercept=intercept,
                    r_squared=float(r_squared),
                    adjusted_r_squared=adjusted_r_squared,
                    rmse=float(rmse),
                    feature_rank=index,
                    feature=feature_name,
                    pearson_correlation=pearson_correlation,
                    coefficient=float(coefficient),
                    standardized_coefficient=standardized,
                )
            )

    return summary_rows, prediction_rows


def write_correlation_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = ["target", "feature", "pearson_correlation", "pair_count"]
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary(
    rows: Sequence[UserAnalysisRow],
    correlation_rows: Sequence[Mapping[str, Any]],
    difficulty_overview_row: DifficultyOverviewRow,
    method_consistency_rows: Sequence[MethodConsistencyRow],
    regression_summary_rows: Sequence[RegressionSummaryRow],
) -> None:
    print(f"Analyzed {len(rows)} strongest users.")
    if not rows:
        return
    best_user = rows[0]
    worst_user = rows[-1]
    total_missing_choice_bets = sum(row.missing_answer_choice_bets for row in rows)
    print(
        "Highest avg_score_non_random_methods:",
        best_user.username,
        best_user.user_id,
        (
            f"{best_user.avg_score_non_random_methods:.3f}"
            if best_user.avg_score_non_random_methods is not None
            else "n/a"
        ),
    )
    print(
        "Lowest avg_score_non_random_methods:",
        worst_user.username,
        worst_user.user_id,
        (
            f"{worst_user.avg_score_non_random_methods:.3f}"
            if worst_user.avg_score_non_random_methods is not None
            else "n/a"
        ),
    )
    print(
        "Shared user difficulty (avg across non-random methods):",
        f"min={difficulty_overview_row.min_avg_score:.3f}",
        f"max={difficulty_overview_row.max_avg_score:.3f}",
        f"range={difficulty_overview_row.range_avg_score:.3f}",
        (
            f"std={difficulty_overview_row.std_avg_score:.3f}"
            if difficulty_overview_row.std_avg_score is not None
            else "std=n/a"
        ),
    )
    method_consistency_by_name = {
        row.method: row for row in method_consistency_rows
    }
    print("Method-to-method correlations:")
    for method_left, method_right in combinations(
        [name for name, _ in METHOD_SCORE_FIELDS], 2
    ):
        matrix_row = method_consistency_by_name.get(method_left)
        correlation = getattr(matrix_row, method_right, None) if matrix_row is not None else None
        if correlation is None:
            continue
        print(
            f"  {METHOD_LABELS.get(method_left, method_left)} vs {METHOD_LABELS.get(method_right, method_right)}:",
            f"{correlation:.3f}",
        )
    print("Top correlations against avg_score_non_random_methods:")
    shown = 0
    for row in correlation_rows:
        if row.get("target") != "avg_score_non_random_methods":
            continue
        corr = row.get("pearson_correlation")
        if corr is None:
            continue
        print(f"  {row['feature']}: {corr:.3f}")
        shown += 1
        if shown >= 5:
            break
    for target in REGRESSION_TARGETS:
        target_rows = [row for row in regression_summary_rows if row.target == target]
        if not target_rows:
            continue
        first_row = target_rows[0]
        print(
            f"Regression {target}:",
            f"R^2={first_row.r_squared:.3f}",
            (
                f"adj_R^2={first_row.adjusted_r_squared:.3f}"
                if first_row.adjusted_r_squared is not None
                else "adj_R^2=n/a"
            ),
            f"rmse={first_row.rmse:.3f}",
        )
    print(
        "Note:",
        "missing_answer_choice_bets are non-binary bets without contract_answers rows",
        f"(currently {total_missing_choice_bets} bets, driven by STONK/PSEUDO_NUMERIC markets).",
    )


def main() -> int:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics(config.metrics_path)
    db_rows = fetch_user_db_rows(config.db)
    analysis_rows = build_analysis_rows(metrics=metrics, db_rows=db_rows)

    csv_path = config.output_dir / "strongest_user_analysis.csv"
    png_path = config.output_dir / "strongest_user_analysis_table.png"
    avg_model_png_path = config.output_dir / "strongest_user_analysis_avg_model_table.png"
    correlation_path = config.output_dir / "strongest_user_feature_correlations.csv"
    difficulty_overview_path = (
        config.output_dir / "strongest_user_difficulty_overview.csv"
    )
    method_consistency_path = (
        config.output_dir / "strongest_user_method_consistency.csv"
    )
    regression_summary_path = config.output_dir / "strongest_user_regression_summary.csv"
    regression_predictions_path = (
        config.output_dir / "strongest_user_regression_predictions.csv"
    )

    write_csv(csv_path, analysis_rows)
    render_table(
        png_path,
        analysis_rows,
        columns=DISPLAY_COLUMNS,
        title="Persistent Experiment Strongest-User Static Analysis (Ranked by Avg Model)",
    )
    render_table(
        avg_model_png_path,
        analysis_rows,
        columns=AVG_MODEL_ONLY_DISPLAY_COLUMNS,
        title="Persistent Experiment Strongest-User Static Analysis (Avg Model Only)",
    )
    correlation_rows = build_correlation_rows(analysis_rows)
    write_correlation_csv(correlation_path, correlation_rows)
    difficulty_overview_row = build_difficulty_overview_row(analysis_rows)
    method_consistency_rows = build_method_consistency_rows(analysis_rows)
    write_model_csv(difficulty_overview_path, [difficulty_overview_row])
    write_model_csv(method_consistency_path, method_consistency_rows)
    regression_summary_rows, regression_prediction_rows = build_regression_rows(
        analysis_rows=analysis_rows,
        correlation_rows=correlation_rows,
        feature_count=config.regression_feature_count,
        feature_corr_threshold=config.regression_feature_corr_threshold,
        ridge_alpha=config.ridge_alpha,
    )
    write_model_csv(regression_summary_path, regression_summary_rows)
    write_model_csv(regression_predictions_path, regression_prediction_rows)
    for target in REGRESSION_TARGETS:
        render_regression_importance_plot(
            config.output_dir
            / f"strongest_user_regression_importance_{_target_slug(target)}.png",
            regression_summary_rows,
            target=target,
        )
        render_regression_fit_plot(
            config.output_dir
            / f"strongest_user_regression_fit_{_target_slug(target)}.png",
            regression_prediction_rows,
            target=target,
        )
    print_summary(
        analysis_rows,
        correlation_rows,
        difficulty_overview_row,
        method_consistency_rows,
        regression_summary_rows,
    )
    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote PNG table: {png_path}")
    print(f"Wrote avg-model PNG table: {avg_model_png_path}")
    print(f"Wrote correlations: {correlation_path}")
    print(f"Wrote difficulty overview: {difficulty_overview_path}")
    print(f"Wrote method consistency: {method_consistency_path}")
    print(f"Wrote regression summary: {regression_summary_path}")
    print(f"Wrote regression predictions: {regression_predictions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
