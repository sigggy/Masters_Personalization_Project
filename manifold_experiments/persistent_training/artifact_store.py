from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Sequence, Tuple


_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]")
_MANIFEST_COMPATIBILITY_KEYS = (
    "base_model",
    "lora_config",
    "optimizer_config",
    "validation_config",
    "lambda_grid",
    "lambda_policy",
    "split_policy",
    "best_checkpoint_semantics",
)


def _sanitize_name(value: str) -> str:
    trimmed = value.strip()
    if not trimmed:
        return "unknown"
    return _SAFE_NAME.sub("_", trimmed)


def _optional_finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _float_history(raw_history: Any) -> Tuple[float, ...]:
    if not isinstance(raw_history, Sequence) or isinstance(raw_history, (str, bytes)):
        return ()
    history: list[float] = []
    for raw_value in raw_history:
        parsed = _optional_finite_float(raw_value)
        if parsed is None:
            continue
        history.append(float(parsed))
    return tuple(history)


@dataclass(frozen=True)
class UserEmaState:
    ema_lambda: float
    lambda_history_tail: Tuple[float, ...]


class PersistentArtifactStore:
    """Writes run-level and per-user durable files for persistent training."""

    def __init__(
        self,
        base_dir: str,
        *,
        run_name: str | None = None,
    ) -> None:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_id = run_name or f"persistent-training-{timestamp}"

        self.run_id = run_id
        self.run_dir = Path(base_dir).expanduser().resolve() / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.users_dir = self.run_dir / "users"
        self.users_dir.mkdir(exist_ok=True)

        self.run_manifest_path = self.run_dir / "run_manifest.json"
        self.run_summary_path = self.run_dir / "run_summary.json"
        self.run_lock_path = self.run_dir / "RUNNING.lock"
        self.run_manifest_session_history_path = self.run_dir / "run_manifest.sessions.jsonl"

    def write_run_manifest(self, payload: Mapping[str, Any]) -> None:
        manifest_payload = dict(payload)
        existing_manifest = self.read_run_manifest()
        if existing_manifest is not None:
            self._validate_manifest_compatibility(
                existing_manifest=existing_manifest,
                new_manifest=manifest_payload,
            )
            manifest_payload = self._merge_manifest_users(
                existing_manifest=existing_manifest,
                new_manifest=manifest_payload,
            )
            self._append_jsonl(
                self.run_manifest_session_history_path,
                [
                    {
                        "recorded_at": self._utcnow_iso(),
                        "manifest": dict(payload),
                    }
                ],
            )
        self._write_json_payload(
            self.run_manifest_path,
            manifest_payload,
            archive_overwrite=True,
        )

    def write_run_summary(self, payload: Mapping[str, Any]) -> None:
        self._write_json_payload(
            self.run_summary_path,
            payload,
            archive_overwrite=False,
        )

    def read_run_manifest(self) -> Mapping[str, Any] | None:
        return self._read_json_mapping(self.run_manifest_path)

    def read_run_summary(self) -> Mapping[str, Any] | None:
        return self._read_json_mapping(self.run_summary_path)

    def archive_run_summary_snapshot(self) -> None:
        if not self.run_summary_path.exists():
            return
        self._archive_path(self.run_summary_path)

    def acquire_run_lock(self) -> Path:
        payload = {
            "run_id": self.run_id,
            "pid": os.getpid(),
            "created_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        try:
            with self.run_lock_path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, indent=2, sort_keys=True))
                handle.write("\n")
        except FileExistsError as exc:
            raise RuntimeError(
                f"Persistent training lock already exists at {self.run_lock_path}. "
                "Only one trainer process is allowed at a time. "
                "If a previous run crashed, delete this lock file manually."
            ) from exc
        return self.run_lock_path

    def release_run_lock(self) -> None:
        if not self.run_lock_path.exists():
            return
        self.run_lock_path.unlink()

    def write_user_state(self, user_id: str, payload: Mapping[str, Any]) -> Path:
        destination = self._user_dir(user_id) / "state.json"
        self._write_json_payload(
            destination,
            payload,
            archive_overwrite=True,
        )
        return destination

    def read_user_state(self, user_id: str) -> Mapping[str, Any] | None:
        destination = self._user_dir(user_id) / "state.json"
        if not destination.exists():
            return None
        try:
            return json.loads(destination.read_text(encoding="utf-8"))
        except Exception:
            return None

    def read_user_checkpoint_meta(self, user_id: str) -> Mapping[str, Any]:
        user_state = self.read_user_state(user_id)
        if not isinstance(user_state, Mapping):
            return {}
        checkpoint_meta = user_state.get("checkpoint_meta")
        if not isinstance(checkpoint_meta, Mapping):
            return {}
        return checkpoint_meta

    def read_user_ema_state(self, user_id: str) -> UserEmaState:
        checkpoint_meta = self.read_user_checkpoint_meta(user_id)
        history = _float_history(checkpoint_meta.get("lambda_history_tail"))
        ema_lambda = _optional_finite_float(checkpoint_meta.get("ema_lambda"))
        if ema_lambda is None:
            if history:
                ema_lambda = history[-1]
            else:
                ema_lambda = 1.0
        return UserEmaState(
            ema_lambda=float(ema_lambda),
            lambda_history_tail=history,
        )

    def write_user_splits(self, user_id: str, payload: MutableMapping[str, Any]) -> Path:
        destination = self._user_dir(user_id) / "splits.json"
        self._write_json_payload(
            destination,
            payload,
            archive_overwrite=True,
        )
        return destination

    def read_user_splits(self, user_id: str) -> Mapping[str, Any] | None:
        destination = self._user_dir(user_id) / "splits.json"
        if not destination.exists():
            return None
        try:
            return json.loads(destination.read_text(encoding="utf-8"))
        except Exception:
            return None

    def write_user_epoch(
        self,
        user_id: str,
        *,
        epoch_index: int,
        payload: Mapping[str, Any],
    ) -> Path:
        epochs_dir = self._user_dir(user_id) / "epochs"
        epochs_dir.mkdir(exist_ok=True)
        destination = epochs_dir / f"epoch_{int(epoch_index)}.json"
        self._write_json_payload(
            destination,
            payload,
            archive_overwrite=True,
        )
        return destination

    def _user_dir(self, user_id: str) -> Path:
        path = self.users_dir / _sanitize_name(user_id)
        path.mkdir(exist_ok=True)
        return path

    @staticmethod
    def _utcnow_iso() -> str:
        return datetime.now(tz=timezone.utc).isoformat()

    def _read_json_mapping(self, path: Path) -> Mapping[str, Any] | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Failed to read JSON mapping at '{path}': {exc}") from exc
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"Expected a JSON object at '{path}'.")
        return dict(payload)

    def _write_json_payload(
        self,
        path: Path,
        payload: Mapping[str, Any],
        *,
        archive_overwrite: bool,
    ) -> None:
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        existing_serialized: str | None = None
        if path.exists():
            existing_serialized = path.read_text(encoding="utf-8")
            if existing_serialized == serialized:
                return
            if archive_overwrite:
                self._archive_existing_payload(path=path, raw_payload=existing_serialized)
        path.write_text(serialized, encoding="utf-8")

    def _archive_path(self, path: Path) -> None:
        if not path.exists():
            return
        self._archive_existing_payload(
            path=path,
            raw_payload=path.read_text(encoding="utf-8"),
        )

    def _archive_existing_payload(self, *, path: Path, raw_payload: str) -> None:
        entry: Dict[str, Any] = {
            "archived_at": self._utcnow_iso(),
            "source_path": path.name,
        }
        try:
            parsed = json.loads(raw_payload)
        except Exception as exc:
            entry["decode_error"] = f"{type(exc).__name__}: {exc}"
            entry["raw_payload"] = raw_payload
        else:
            entry["payload"] = parsed
        self._append_jsonl(self._history_path_for(path), [entry])

    @staticmethod
    def _history_path_for(path: Path) -> Path:
        if path.suffix:
            return path.with_suffix(".history.jsonl")
        return path.with_name(f"{path.name}.history.jsonl")

    @staticmethod
    def _merge_manifest_users(
        *,
        existing_manifest: Mapping[str, Any],
        new_manifest: Mapping[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(existing_manifest)
        existing_users = {
            str(value)
            for value in existing_manifest.get("users_included", [])
            if isinstance(value, str) and value.strip()
        }
        new_users = {
            str(value)
            for value in new_manifest.get("users_included", [])
            if isinstance(value, str) and value.strip()
        }
        merged["users_included"] = sorted(existing_users | new_users)
        return merged

    def _validate_manifest_compatibility(
        self,
        *,
        existing_manifest: Mapping[str, Any],
        new_manifest: Mapping[str, Any],
    ) -> None:
        incompatible_keys = [
            key
            for key in _MANIFEST_COMPATIBILITY_KEYS
            if key in existing_manifest
            and key in new_manifest
            and existing_manifest.get(key) != new_manifest.get(key)
        ]
        if not incompatible_keys:
            return
        raise RuntimeError(
            "Persistent training run directory already contains incompatible manifest "
            f"settings for keys {incompatible_keys}. Use a new run_name/log_dir when the "
            "training configuration changes."
        )

    @staticmethod
    def _append_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
        if not records:
            return
        with path.open("a", encoding="utf-8") as sink:
            for record in records:
                sink.write(json.dumps(record, sort_keys=True))
                sink.write(os.linesep)


__all__ = ["PersistentArtifactStore", "UserEmaState"]
