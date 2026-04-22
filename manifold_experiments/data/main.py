"""CLI orchestrator for experiment data visualizations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from . import data_helpers as helpers
from .graphs import (
    round_performance,
    comment_correlation,
    method_scatter,
    method_accuracy_distribution,
    method_split_half_improvement,
    persistent_metrics,
)

GRAPH_CHOICES = {
    "round": round_performance.run,
    "comments": comment_correlation.run,
    "methods": method_scatter.run,
    "method_accuracy": method_accuracy_distribution.run,
    "method_improvement": method_split_half_improvement.run,
    "persistent_option1": persistent_metrics.run_option1,
    "persistent_option2": persistent_metrics.run_option2,
}
SCORES_GRAPH_CHOICES = {
    "round",
    "comments",
    "methods",
    "method_accuracy",
    "method_improvement",
}
PERSISTENT_METRICS_GRAPH_CHOICES = {
    "persistent_option1",
    "persistent_option2",
}

EXPERIMENT_CHOICES = {"rag", "main_experiment", "agent_experiment", "persistent_experiment"}
PRIMARY_METHOD_ORDER = (
    "llm_rag_baseline",
    "llm_rag",
    "persistent_adapter",
    "llm_lora",
    "llm_baseline",
    "gemini_baseline",
    "llm_agent",
    "random_baseline",
)
GRAPH_EXCLUDED_USER_IDS = {
    "gIQ6gmJBOacQH0JkEUDGXVCKMXu2",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate experiment data summaries and graphs.",
    )
    parser.add_argument(
        "--experiment",
        choices=sorted(EXPERIMENT_CHOICES),
        default="rag",
        help="Which experiment's logs to summarize.",
    )
    parser.add_argument(
        "--mode",
        choices=["all", *GRAPH_CHOICES.keys()],
        default="all",
        help="Which graph(s) to produce.",
    )
    parser.add_argument(
        "--log-dir",
        required=True,
        help="Path to the experiment run directory (contains manifest.json and scores.jsonl).",
    )
    return parser.parse_args()


def _resolve_log_dir(path_str: str) -> Path:
    log_dir = Path(path_str).expanduser().resolve()
    if not log_dir.is_dir():
        raise SystemExit(f"Provided log_dir is not a directory: {log_dir}")
    return log_dir


def _ensure_scores(log_dir: Path) -> Path:
    scores_path = log_dir / "scores.jsonl"
    if not scores_path.exists():
        raise SystemExit(f"Missing scores.jsonl in {log_dir}")
    return scores_path


def _ensure_metrics(log_dir: Path) -> Path:
    metrics_path = log_dir / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(f"Missing metrics.json in {log_dir}")
    return metrics_path


def _load_metrics(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in metrics file: {path}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"Expected object payload in metrics file: {path}")
    return payload


def _filter_graph_rows_by_user(
    rows: List[Dict[str, Any]],
    *,
    excluded_user_ids: set[str],
) -> List[Dict[str, Any]]:
    if not excluded_user_ids:
        return rows
    return [
        dict(row)
        for row in rows
        if str(row.get("user_id", "")).strip() not in excluded_user_ids
    ]


def _filter_persistent_metrics_payload(
    payload: Optional[Mapping[str, Any]],
    *,
    excluded_user_ids: set[str],
) -> Optional[Mapping[str, Any]]:
    if payload is None or not excluded_user_ids:
        return payload

    per_user = payload.get("per_user_accuracy")
    if not isinstance(per_user, list):
        return payload

    filtered_per_user = [
        dict(row)
        for row in per_user
        if isinstance(row, Mapping)
        and str(row.get("user_id", "")).strip() not in excluded_user_ids
    ]
    filtered_payload = dict(payload)
    filtered_payload["per_user_accuracy"] = filtered_per_user
    return filtered_payload


def _select_primary_summary(
    method_summaries: Mapping[str, helpers.MethodSummary],
) -> Optional[helpers.MethodSummary]:
    for method_name in PRIMARY_METHOD_ORDER:
        candidate = method_summaries.get(method_name)
        if candidate is not None and candidate.total_bets > 0:
            return candidate

    for method_name, summary in method_summaries.items():
        if method_name != "random_baseline" and summary.total_bets > 0:
            return summary

    for summary in method_summaries.values():
        if summary.total_bets > 0:
            return summary

    return None


def main() -> None:
    args = _parse_args()
    experiment = args.experiment
    log_dir = _resolve_log_dir(args.log_dir)
    run_name = log_dir.name
    persistent_scores_path = (log_dir / "scores.jsonl") if (log_dir / "scores.jsonl").exists() else None

    selected_graphs: List[str]
    if args.mode == "all":
        selected_graphs = list(GRAPH_CHOICES.keys())
        if experiment != "persistent_experiment":
            selected_graphs = [
                graph
                for graph in selected_graphs
                if graph not in PERSISTENT_METRICS_GRAPH_CHOICES
            ]
    else:
        selected_graphs = [args.mode]

    requires_scores = any(graph in SCORES_GRAPH_CHOICES for graph in selected_graphs)
    requires_metrics = any(
        graph in PERSISTENT_METRICS_GRAPH_CHOICES for graph in selected_graphs
    )

    scores_path: Optional[Path] = None
    method_summaries: Dict[str, helpers.MethodSummary] = {}
    rag_summary = helpers.MethodSummary(method_name="llm_rag_baseline")
    llm_baseline_summary = helpers.MethodSummary(method_name="llm_baseline")
    random_baseline_summary = helpers.RandomBaselineSummary()
    per_user_rows: List[Dict[str, Any]] = []
    per_user_method_rows: List[Dict[str, Any]] = []
    if requires_scores:
        scores_path = _ensure_scores(log_dir)
        method_names = helpers.discover_method_names(scores_path)
        method_summaries = {
            name: helpers.summarize_method(
                scores_path,
                method_name=name,
                use_score_fallback=(name == "llm_rag_baseline"),
            )
            for name in method_names
        }

        selected_primary = _select_primary_summary(method_summaries)
        if selected_primary is None:
            print("No method summaries found; score-based graphs may be skipped.")
        else:
            rag_summary = selected_primary
            if rag_summary.method_name not in {"llm_rag", "llm_rag_baseline"}:
                print(
                    f"Using '{rag_summary.method_name}' as primary method for comment correlation."
                )

        llm_baseline_summary = method_summaries.get("llm_baseline") or helpers.MethodSummary(
            method_name="llm_baseline"
        )
        random_baseline_summary = helpers.summarize_random_baseline_from_scores(scores_path)

        if random_baseline_summary.total_rounds == 0:
            for fallback_name in ("random_ground_truth.jsonl", "ground_truth.jsonl"):
                fallback_path = log_dir / fallback_name
                if fallback_path.exists():
                    if fallback_name == "ground_truth.jsonl":
                        print(
                            "Found legacy ground_truth.jsonl; using it for random baseline data."
                        )
                    random_baseline_summary = helpers.summarize_random_baseline_file(
                        fallback_path
                    )
                    break
            else:
                print(
                    "Warning: no random baseline data found; score-based metrics will show zeros for random baseline."
                )

        postgres_uri = helpers.load_postgres_uri()
        if postgres_uri:
            comment_counts = helpers.fetch_comment_counts(postgres_uri)
            if not comment_counts:
                print("Unable to retrieve comment counts; comment correlation plot may be empty.")
        else:
            comment_counts = {}
            print("POSTGRES_URI not found in environment/.env; skipping comment count lookup.")

        per_user_rows = helpers.per_user_accuracy_rows(rag_summary, comment_counts)
        per_user_method_rows = helpers.per_user_method_points(method_summaries)

    persistent_metrics_payload: Optional[Mapping[str, Any]] = None
    if requires_metrics:
        persistent_metrics_path = _ensure_metrics(log_dir)
        persistent_metrics_payload = _load_metrics(persistent_metrics_path)

    graph_per_user_rows = _filter_graph_rows_by_user(
        per_user_rows,
        excluded_user_ids=GRAPH_EXCLUDED_USER_IDS,
    )
    graph_per_user_method_rows = _filter_graph_rows_by_user(
        per_user_method_rows,
        excluded_user_ids=GRAPH_EXCLUDED_USER_IDS,
    )
    graph_persistent_metrics_payload = _filter_persistent_metrics_payload(
        persistent_metrics_payload,
        excluded_user_ids=GRAPH_EXCLUDED_USER_IDS,
    )
    if GRAPH_EXCLUDED_USER_IDS:
        excluded_display = ", ".join(sorted(GRAPH_EXCLUDED_USER_IDS))
        print(f"Excluding graph-only users: {excluded_display}")

    output_dir = helpers.prepare_output_dir(experiment, run_name)
    helpers.copy_manifest(log_dir, output_dir)

    if requires_scores:
        metrics_path = output_dir / "overall_metrics.json"
        helpers.write_metrics(
            metrics_path,
            run_name=run_name,
            log_dir=log_dir,
            rag=rag_summary,
            llm_baseline=llm_baseline_summary,
            random_baseline=random_baseline_summary,
            per_user_accuracy_rows=per_user_rows,
            extra_method_summaries=method_summaries,
        )

    for graph in selected_graphs:
        print(f"Generating graph '{graph}'…")
        runner = GRAPH_CHOICES[graph]
        if graph == "round":
            if rag_summary.total_bets:
                runner(
                    primary_summary=rag_summary,
                    method_summaries=method_summaries,
                    random_baseline_summary=random_baseline_summary,
                    output_dir=output_dir,
                )
            else:
                print("Skipping round graph (no primary method data).")
        elif graph == "comments":
            runner(per_user_rows=graph_per_user_rows, output_dir=output_dir)
        elif graph == "methods":
            runner(per_user_method_rows=graph_per_user_method_rows, output_dir=output_dir)
        elif graph == "method_accuracy":
            runner(per_user_method_rows=graph_per_user_method_rows, output_dir=output_dir)
        elif graph == "method_improvement":
            if scores_path is None:
                print("Skipping method_improvement graph (scores.jsonl unavailable).")
                continue
            runner(scores_path=scores_path, output_dir=output_dir)
        elif graph in PERSISTENT_METRICS_GRAPH_CHOICES:
            if graph_persistent_metrics_payload is None:
                print(f"Skipping {graph} graph (metrics.json unavailable).")
                continue
            if graph == "persistent_option1":
                runner(
                    metrics_payload=graph_persistent_metrics_payload,
                    output_dir=output_dir,
                    scores_path=persistent_scores_path,
                )
            else:
                runner(metrics_payload=graph_persistent_metrics_payload, output_dir=output_dir)
    print(f"Wrote artifacts to {output_dir}")


if __name__ == "__main__":  # pragma: no cover
    main()
