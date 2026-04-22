from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Sequence

_EPOCH_FILE_RE = re.compile(r"^epoch_(\d+)\.json$")


def _utcnow_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to read JSON file '{path}': {exc}") from exc


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _coerce_nonnegative_float(value: Any, *, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{field_name} must be numeric.") from exc
    if not math.isfinite(parsed):
        raise RuntimeError(f"{field_name} must be finite.")
    if parsed < 0.0:
        raise RuntimeError(f"{field_name} must be non-negative.")
    return float(parsed)


def _coerce_nonnegative_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _empty_train_token_usage_totals() -> Dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
    }


def _normalize_train_token_usage(payload: Any) -> Dict[str, int] | None:
    if not isinstance(payload, Mapping):
        return None
    input_tokens = _coerce_nonnegative_int(payload.get("input_tokens"))
    output_tokens = _coerce_nonnegative_int(payload.get("output_tokens"))
    total_tokens = _coerce_nonnegative_int(payload.get("total_tokens"))
    calls = _coerce_nonnegative_int(payload.get("calls"))
    if total_tokens <= 0:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": int(total_tokens),
        "calls": int(calls),
    }


def _add_train_token_usage_totals(target: Dict[str, int], usage: Mapping[str, Any]) -> None:
    target["input_tokens"] = target.get("input_tokens", 0) + _coerce_nonnegative_int(
        usage.get("input_tokens")
    )
    target["output_tokens"] = target.get("output_tokens", 0) + _coerce_nonnegative_int(
        usage.get("output_tokens")
    )
    target["total_tokens"] = target.get("total_tokens", 0) + _coerce_nonnegative_int(
        usage.get("total_tokens")
    )
    target["calls"] = target.get("calls", 0) + _coerce_nonnegative_int(usage.get("calls"))


def _finalize_train_token_usage_totals(payload: Mapping[str, Any]) -> Dict[str, int]:
    return {
        "input_tokens": _coerce_nonnegative_int(payload.get("input_tokens")),
        "output_tokens": _coerce_nonnegative_int(payload.get("output_tokens")),
        "total_tokens": _coerce_nonnegative_int(payload.get("total_tokens")),
        "calls": _coerce_nonnegative_int(payload.get("calls")),
    }


def _normalize_train_usage(payload: Any) -> Dict[str, int] | None:
    normalized = _normalize_train_token_usage(payload)
    if normalized is None:
        return None
    return {
        "input_tokens": _coerce_nonnegative_int(normalized.get("input_tokens")),
        "output_tokens": _coerce_nonnegative_int(normalized.get("output_tokens")),
        "total_tokens": _coerce_nonnegative_int(normalized.get("total_tokens")),
        "calls": _coerce_nonnegative_int(normalized.get("calls")),
    }


def _token_usage_equal(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    fields = ("input_tokens", "output_tokens", "total_tokens", "calls")
    return all(_coerce_nonnegative_int(left.get(field)) == _coerce_nonnegative_int(right.get(field)) for field in fields)


@dataclass(frozen=True)
class UserRepairResult:
    user_id: str
    summary_entry: Dict[str, Any]
    training_time_seconds: float
    training_token_usage_source: str
    training_token_usage: Dict[str, int]
    warnings: tuple[str, ...]
    state_payload: Dict[str, Any]


@dataclass(frozen=True)
class RepairReport:
    run_dir: Path
    run_summary: Dict[str, Any]
    run_manifest: Dict[str, Any]
    users: tuple[UserRepairResult, ...]
    warnings: tuple[str, ...]

    def to_json_payload(self) -> Dict[str, Any]:
        return {
            "generated_at": _utcnow_iso(),
            "run_dir": str(self.run_dir),
            "user_count": len(self.users),
            "warnings": list(self.warnings),
            "run_summary_total_training_seconds": self.run_summary.get(
                "total_training_seconds", 0.0
            ),
            "users": [
                {
                    "user_id": result.user_id,
                    "training_time_seconds": result.training_time_seconds,
                    "training_token_usage_source": result.training_token_usage_source,
                    "training_token_usage": dict(result.training_token_usage),
                    "warnings": list(result.warnings),
                }
                for result in self.users
            ],
        }


def repair_training_run(
    *,
    run_dir: str,
    apply: bool = False,
    repair_manifest: bool = True,
    fill_missing_state_token_usage: bool = True,
) -> RepairReport:
    resolved_run_dir = Path(run_dir).expanduser().resolve()
    if not resolved_run_dir.exists() or not resolved_run_dir.is_dir():
        raise RuntimeError(f"Run directory does not exist: {resolved_run_dir}")

    users_dir = resolved_run_dir / "users"
    if not users_dir.exists() or not users_dir.is_dir():
        raise RuntimeError(f"Missing users directory: {users_dir}")

    summary_path = resolved_run_dir / "run_summary.json"
    manifest_path = resolved_run_dir / "run_manifest.json"

    existing_summary = _read_existing_mapping(summary_path)
    existing_manifest = _read_existing_mapping(manifest_path)

    user_results = _repair_users(
        users_dir=users_dir,
        fill_missing_state_token_usage=fill_missing_state_token_usage,
    )
    warnings: list[str] = []
    for result in user_results:
        warnings.extend(result.warnings)

    run_summary = _build_run_summary(
        run_dir=resolved_run_dir,
        existing_summary=existing_summary,
        user_results=user_results,
    )
    run_manifest = _build_run_manifest(
        run_dir=resolved_run_dir,
        existing_manifest=existing_manifest,
        existing_summary=run_summary,
        user_results=user_results,
        repair_manifest=repair_manifest,
    )

    report = RepairReport(
        run_dir=resolved_run_dir,
        run_summary=run_summary,
        run_manifest=run_manifest,
        users=tuple(user_results),
        warnings=tuple(warnings),
    )

    if apply:
        if repair_manifest:
            _write_json(manifest_path, run_manifest)
        elif existing_manifest is not None and manifest_path.exists():
            _write_json(manifest_path, existing_manifest)
        _write_json(summary_path, run_summary)
        for result in user_results:
            user_dir = users_dir / _sanitize_name(result.user_id)
            _write_json(user_dir / "state.json", result.state_payload)
        _write_json(resolved_run_dir / "repair_report.json", report.to_json_payload())

    return report


def _sanitize_name(value: str) -> str:
    safe = value.strip()
    if not safe:
        return "unknown"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", safe)


def _read_existing_mapping(path: Path) -> Dict[str, Any] | None:
    if not path.exists():
        return None
    payload = _read_json(path)
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"Expected JSON object at '{path}'.")
    return dict(payload)


def _repair_users(
    *,
    users_dir: Path,
    fill_missing_state_token_usage: bool,
) -> list[UserRepairResult]:
    results: list[UserRepairResult] = []
    for user_dir in sorted(users_dir.iterdir(), key=lambda path: path.name):
        if not user_dir.is_dir():
            continue
        results.append(
            _repair_single_user(
                user_dir=user_dir,
                fill_missing_state_token_usage=fill_missing_state_token_usage,
            )
        )
    if not results:
        raise RuntimeError(f"No user artifact directories found under '{users_dir}'.")
    return results


def _repair_single_user(
    *,
    user_dir: Path,
    fill_missing_state_token_usage: bool,
) -> UserRepairResult:
    state_path = user_dir / "state.json"
    split_path = user_dir / "splits.json"
    if not state_path.exists():
        raise RuntimeError(f"Missing state.json for user directory '{user_dir}'.")
    if not split_path.exists():
        raise RuntimeError(f"Missing splits.json for user directory '{user_dir}'.")

    state_payload = _read_json(state_path)
    if not isinstance(state_payload, Mapping):
        raise RuntimeError(f"state.json must contain a JSON object: {state_path}")
    state = dict(state_payload)

    user_id_raw = state.get("user_id")
    if not isinstance(user_id_raw, str) or not user_id_raw.strip():
        raise RuntimeError(f"state.json is missing a valid user_id: {state_path}")
    user_id = user_id_raw.strip()

    epoch_payloads = _load_epoch_payloads(user_dir=user_dir, user_id=user_id)
    training_time_seconds = sum(
        _coerce_nonnegative_float(
            payload.get("epoch_total_training_seconds", 0.0),
            field_name=f"{path}.epoch_total_training_seconds",
        )
        for path, payload in epoch_payloads
    )
    epoch_training_token_usage = _sum_epoch_training_token_usage(
        epoch_payloads=epoch_payloads,
        user_id=user_id,
    )

    checkpoint_meta = state.get("checkpoint_meta")
    if checkpoint_meta is None:
        checkpoint_meta = {}
        state["checkpoint_meta"] = checkpoint_meta
    if not isinstance(checkpoint_meta, MutableMapping):
        checkpoint_meta = dict(checkpoint_meta)
        state["checkpoint_meta"] = checkpoint_meta

    state_training_token_usage = _normalize_train_usage(
        checkpoint_meta.get("training_token_usage")
    )
    warnings: list[str] = []
    training_token_usage_source = "state"
    selected_training_token_usage = state_training_token_usage

    if state_training_token_usage is None or state_training_token_usage.get("total_tokens", 0) <= 0:
        selected_training_token_usage = epoch_training_token_usage
        training_token_usage_source = "epochs"
        if fill_missing_state_token_usage and selected_training_token_usage.get("total_tokens", 0) > 0:
            checkpoint_meta["training_token_usage"] = _finalize_train_token_usage_totals(
                selected_training_token_usage
            )
    elif not _token_usage_equal(state_training_token_usage, epoch_training_token_usage):
        warnings.append(
            "training_token_usage mismatch between state checkpoint_meta and epoch artifacts"
        )

    if selected_training_token_usage is None:
        selected_training_token_usage = _empty_train_token_usage_totals()
        training_token_usage_source = "missing"

    summary_entry = {
        "best_epoch": state.get("best_epoch"),
        "best_lambda": state.get("best_lambda"),
        "best_val_metric": state.get("best_val_metric"),
        "checkpoint_meta": dict(checkpoint_meta),
        "epochs_completed": state.get("epochs_completed"),
        "last_error": state.get("last_error"),
        "status": state.get("status"),
        "total_training_seconds": training_time_seconds,
        "updated_at": state.get("updated_at"),
    }
    return UserRepairResult(
        user_id=user_id,
        summary_entry=summary_entry,
        training_time_seconds=training_time_seconds,
        training_token_usage_source=training_token_usage_source,
        training_token_usage=_finalize_train_token_usage_totals(selected_training_token_usage),
        warnings=tuple(warnings),
        state_payload=state,
    )


def _load_epoch_payloads(*, user_dir: Path, user_id: str) -> list[tuple[Path, Dict[str, Any]]]:
    epochs_dir = user_dir / "epochs"
    if not epochs_dir.exists():
        return []
    payloads: list[tuple[Path, Dict[str, Any]]] = []
    indexed_paths: list[tuple[int, Path]] = []
    for path in epochs_dir.iterdir():
        if not path.is_file():
            continue
        match = _EPOCH_FILE_RE.match(path.name)
        if match is None:
            continue
        indexed_paths.append((int(match.group(1)), path))
    for _, path in sorted(indexed_paths, key=lambda item: item[0]):
        payload = _read_json(path)
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"Epoch artifact must be a JSON object: {path}")
        payloads.append((path, dict(payload)))
    return payloads


def _sum_epoch_training_token_usage(
    *,
    epoch_payloads: Sequence[tuple[Path, Mapping[str, Any]]],
    user_id: str,
) -> Dict[str, int]:
    totals = _empty_train_token_usage_totals()
    for path, payload in epoch_payloads:
        normalized = _normalize_train_usage(payload.get("training_token_usage_epoch"))
        if normalized is None:
            continue
        _add_train_token_usage_totals(totals, normalized)
    return _finalize_train_token_usage_totals(totals)


def _build_run_summary(
    *,
    run_dir: Path,
    existing_summary: Mapping[str, Any] | None,
    user_results: Sequence[UserRepairResult],
) -> Dict[str, Any]:
    users_payload = {
        result.user_id: dict(result.summary_entry)
        for result in sorted(user_results, key=lambda result: result.user_id)
    }
    total_training_seconds = sum(result.training_time_seconds for result in user_results)
    summary: Dict[str, Any] = {
        "run_id": run_dir.name,
        "created_at": _utcnow_iso(),
        "started_at": None,
        "ended_at": None,
        "failure_count": 0,
        "total_training_seconds": total_training_seconds,
        "run_mode": "budget",
        "updated_at": _utcnow_iso(),
        "users": users_payload,
    }
    if existing_summary is not None:
        if isinstance(existing_summary.get("run_id"), str):
            summary["run_id"] = existing_summary.get("run_id")
        if isinstance(existing_summary.get("created_at"), str):
            summary["created_at"] = existing_summary.get("created_at")
        if existing_summary.get("started_at") is not None:
            summary["started_at"] = existing_summary.get("started_at")
        if existing_summary.get("ended_at") is not None:
            summary["ended_at"] = existing_summary.get("ended_at")
        if isinstance(existing_summary.get("run_mode"), str):
            summary["run_mode"] = existing_summary.get("run_mode")
        summary["failure_count"] = _coerce_nonnegative_int(existing_summary.get("failure_count"))
        if isinstance(existing_summary.get("budget"), Mapping):
            summary["budget"] = dict(existing_summary.get("budget"))
    budget = summary.get("budget")
    if not isinstance(budget, Mapping):
        summary["budget"] = {"epochs_per_user": None, "user_ids": sorted(users_payload.keys())}
    else:
        existing_user_ids = [
            str(value)
            for value in budget.get("user_ids", [])
            if isinstance(value, str) and value.strip()
        ]
        merged_user_ids = sorted(set(existing_user_ids) | set(users_payload.keys()))
        repaired_budget = dict(budget)
        repaired_budget["user_ids"] = merged_user_ids
        summary["budget"] = repaired_budget
    return summary


def _build_run_manifest(
    *,
    run_dir: Path,
    existing_manifest: Mapping[str, Any] | None,
    existing_summary: Mapping[str, Any],
    user_results: Sequence[UserRepairResult],
    repair_manifest: bool,
) -> Dict[str, Any]:
    if existing_manifest is None:
        manifest: Dict[str, Any] = {
            "run_id": existing_summary.get("run_id", run_dir.name),
            "created_at": existing_summary.get("created_at", _utcnow_iso()),
            "users_included": sorted(result.user_id for result in user_results),
        }
        if isinstance(existing_summary.get("budget"), Mapping):
            manifest["config"] = {"repaired_budget": dict(existing_summary.get("budget"))}
        return manifest
    if not repair_manifest:
        return dict(existing_manifest)
    manifest = dict(existing_manifest)
    existing_user_ids = [
        str(value)
        for value in manifest.get("users_included", [])
        if isinstance(value, str) and value.strip()
    ]
    merged_user_ids = sorted(set(existing_user_ids) | {result.user_id for result in user_results})
    manifest["users_included"] = merged_user_ids
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Repair persistent-training run_summary/run_manifest from per-user artifacts."
    )
    parser.add_argument("--run-dir", required=True, help="Path to the persistent training run dir.")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write repaired files back into the run directory.",
    )
    parser.add_argument(
        "--skip-manifest",
        action="store_true",
        help="Leave run_manifest.json unchanged.",
    )
    parser.add_argument(
        "--skip-fill-missing-state-token-usage",
        action="store_true",
        help="Do not backfill checkpoint_meta.training_token_usage from epoch files when missing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    report = repair_training_run(
        run_dir=args.run_dir,
        apply=bool(args.apply),
        repair_manifest=not bool(args.skip_manifest),
        fill_missing_state_token_usage=not bool(args.skip_fill_missing_state_token_usage),
    )
    print(json.dumps(report.to_json_payload(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
