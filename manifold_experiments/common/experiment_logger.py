"""Utilities for organizing experiment artifacts and metrics per run."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence


_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]")


def _sanitize_name(value: str) -> str:
    """Return a filesystem-friendly version of an identifier."""

    trimmed = value.strip()
    if not trimmed:
        return "unknown"
    return _SAFE_NAME.sub("_", trimmed)


class ExperimentLogger:
    """Helper for recording manifest, per-round scores, and user drill-down data."""

    def __init__(
        self,
        base_dir: str,
        *,
        run_name: Optional[str] = None,
        manifest: Optional[Mapping[str, Any]] = None,
        user_details_enabled: bool = True,
    ) -> None:
        self._base_dir = Path(base_dir).expanduser().resolve()
        timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        self._run_name = run_name or f"run-{timestamp}"
        self.run_dir = self._base_dir / self._run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._user_details_enabled = user_details_enabled

        self._manifest_path = self.run_dir / "manifest.json"
        self._scores_path = self.run_dir / "scores.jsonl"
        self._metrics_path = self.run_dir / "metrics.json"
        self._error_path = self.run_dir / "error.json"
        self._users_dir = self.run_dir / "users"
        if self._user_details_enabled:
            self._users_dir.mkdir(exist_ok=True)

        if manifest is not None:
            self.write_manifest(manifest)

    @property
    def run_name(self) -> str:
        """Return the run identifier."""

        return self._run_name

    def write_manifest(self, payload: Mapping[str, Any]) -> None:
        """Persist the immutable experiment configuration."""

        if self._manifest_path.exists():
            raise RuntimeError("Manifest already written for this run.")
        self._manifest_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _append_jsonl(self, path: Path, records: Sequence[MutableMapping[str, Any]]) -> None:
        if not records:
            return
        with path.open("a", encoding="utf-8") as sink:
            for record in records:
                record.setdefault("run_name", self._run_name)
                sink.write(json.dumps(record, sort_keys=True))
                sink.write(os.linesep)

    def log_round(self, record: MutableMapping[str, Any]) -> None:
        self._append_jsonl(self._scores_path, [record])

    def log_round_batch(self, records: Sequence[MutableMapping[str, Any]]) -> None:
        self._append_jsonl(self._scores_path, records)

    def write_user_details(
        self,
        user_id: str,
        payload: Mapping[str, Any],
    ) -> Path:
        """Write a JSON blob containing per-round details for a single user."""

        if not self._user_details_enabled:
            raise RuntimeError("User detail logging is disabled for this run.")
        self._users_dir.mkdir(exist_ok=True)
        filename = f"{_sanitize_name(user_id)}.json"
        destination = self._users_dir / filename
        destination.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return destination

    def write_errors(self, payload: Mapping[str, Any]) -> None:
        self._error_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def write_metrics(self, metrics: Mapping[str, Any]) -> None:
        self._metrics_path.write_text(
            json.dumps(metrics, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def write_metrics_snapshot(
        self,
        *,
        requested_users: int,
        per_user_metrics: Sequence[Mapping[str, Any]],
        total_rounds: int,
        method_totals: Mapping[str, float],
        method_rounds: Mapping[str, int],
        total_failed: int,
        failed_users: Sequence[str] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        methods = {
            name: {
                "total_correct": total,
                "rounds": method_rounds.get(name, 0),
                "accuracy": (total / method_rounds[name]) if method_rounds.get(name) else None,
            }
            for name, total in method_totals.items()
        }
        summary = {
            "completed_at": datetime.now(tz=timezone.utc).isoformat(),
            "requested_user_count": requested_users,
            "users_with_rounds": len(per_user_metrics),
            "total_rounds": total_rounds,
            "failed_rounds": total_failed,
            "failed_users": list(failed_users or []),
            "methods": methods,
            "per_user_accuracy": list(per_user_metrics),
        }
        if extra:
            summary.update(extra)
        self.write_metrics(summary)
        return summary


__all__ = ["ExperimentLogger"]
