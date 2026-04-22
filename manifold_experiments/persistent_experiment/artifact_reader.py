from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class SplitPayload(BaseModel):
    """Typed view of users/<user_id>/splits.json."""

    model_config = ConfigDict(extra="ignore")

    train_ids: Tuple[str, ...] = ()
    val_ids: Tuple[str, ...] = ()
    test_ids: Tuple[str, ...] = ()
    counts: Dict[str, int] = Field(default_factory=dict)
    generated_at: Optional[str] = None


class UserStatePayload(BaseModel):
    """Typed view of users/<user_id>/state.json."""

    model_config = ConfigDict(extra="allow")

    user_id: str
    epochs_completed: int
    best_epoch: Optional[int] = None
    best_val_metric: Optional[float] = None
    best_lambda: Optional[float] = None
    status: str
    last_error: Optional[str] = None
    updated_at: str
    checkpoint_meta: Dict[str, Any] = Field(default_factory=dict)


class UserEvaluationSpec(BaseModel):
    """Per-user evaluation contract consumed by persistent_experiment."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    test_ids: Tuple[str, ...]
    checkpoint_tag: str
    selected_epoch_index: int
    lambda_value: float
    checkpoint_selection_reason: Literal["baked"]
    split_test_count: int
    test_count_after_limit: int
    training_token_usage: Dict[str, int] = Field(default_factory=dict)
    training_time_seconds: float = 0.0


class ArtifactDiscoveryResult(BaseModel):
    """Reader output used by experiment setup."""

    model_config = ConfigDict(frozen=True)

    run_manifest: Dict[str, Any]
    user_specs: Tuple[UserEvaluationSpec, ...]
    invalid_user_reasons: Dict[str, str]
    training_run_total_seconds: float = 0.0


@dataclass(frozen=True)
class _LoadedUserArtifacts:
    split: SplitPayload
    state: UserStatePayload


class PersistentArtifactReader:
    """Loads and validates persistent-training run artifacts."""

    def __init__(self, training_run_dir: str) -> None:
        self.run_dir = Path(training_run_dir).expanduser().resolve()
        self.run_manifest_path = self.run_dir / "run_manifest.json"
        self.run_summary_path = self.run_dir / "run_summary.json"
        self.users_dir = self.run_dir / "users"

    def discover_user_specs(
        self,
        *,
        user_ids: Optional[Sequence[str]],
        strong_user_limit: Optional[int],
        max_bets_per_user: Optional[int],
    ) -> ArtifactDiscoveryResult:
        run_manifest = self._load_run_manifest()
        run_training_total_seconds, run_training_by_user = self._load_run_summary_timing()
        loaded_users, invalid_user_reasons = self._load_user_artifacts()
        selected_user_ids = self._select_user_ids(
            loaded_users=loaded_users,
            user_ids=user_ids,
            strong_user_limit=strong_user_limit,
        )
        user_specs: list[UserEvaluationSpec] = []
        for user_id in selected_user_ids:
            loaded = loaded_users.get(user_id)
            if loaded is None:
                raise RuntimeError(
                    f"Selected user '{user_id}' has no parsed artifacts. This should never happen."
                )
            user_specs.append(
                self._resolve_user_spec(
                    user_id=user_id,
                    loaded=loaded,
                    max_bets_per_user=max_bets_per_user,
                    training_time_seconds=self._resolve_user_training_time_seconds(
                        user_id=user_id,
                        users_payload=run_training_by_user,
                    ),
                )
            )
        if not user_specs:
            raise RuntimeError(
                "No users are available for persistent_experiment after artifact validation/filtering."
            )
        return ArtifactDiscoveryResult(
            run_manifest=run_manifest,
            user_specs=tuple(user_specs),
            invalid_user_reasons=invalid_user_reasons,
            training_run_total_seconds=run_training_total_seconds,
        )

    def _load_run_manifest(self) -> Dict[str, Any]:
        if not self.run_manifest_path.exists():
            raise RuntimeError(
                f"Missing run_manifest.json in training run directory: {self.run_manifest_path}"
            )
        payload = self._read_json_file(self.run_manifest_path)
        if not isinstance(payload, dict):
            raise RuntimeError(f"run_manifest.json must be a JSON object: {self.run_manifest_path}")
        return dict(payload)

    def _load_run_summary_timing(self) -> Tuple[float, Mapping[str, Any]]:
        if not self.run_summary_path.exists():
            raise RuntimeError(
                f"Missing run_summary.json in training run directory: {self.run_summary_path}"
            )
        payload = self._read_json_file(self.run_summary_path)
        if not isinstance(payload, Mapping):
            raise RuntimeError(
                f"run_summary.json must be a JSON object: {self.run_summary_path}"
            )
        run_total_seconds = self._coerce_nonnegative_float(
            payload.get("total_training_seconds"),
            field_name="run_summary.total_training_seconds",
        )
        users_payload = payload.get("users")
        if not isinstance(users_payload, Mapping):
            raise RuntimeError(
                f"run_summary.json must include a users object: {self.run_summary_path}"
            )
        return run_total_seconds, users_payload

    def _load_user_artifacts(
        self,
    ) -> Tuple[Dict[str, _LoadedUserArtifacts], Dict[str, str]]:
        if not self.users_dir.exists() or not self.users_dir.is_dir():
            raise RuntimeError(f"Missing users directory in training run artifacts: {self.users_dir}")

        loaded: Dict[str, _LoadedUserArtifacts] = {}
        invalid: Dict[str, str] = {}

        for user_dir in sorted(self.users_dir.iterdir(), key=lambda path: path.name):
            if not user_dir.is_dir():
                raise RuntimeError(
                    f"Found non-directory entry in users/ artifacts: {user_dir}"
                )
            split_path = user_dir / "splits.json"
            state_path = user_dir / "state.json"
            if not split_path.exists():
                raise RuntimeError(
                    f"User artifacts for '{user_dir.name}' are missing splits.json."
                )
            if not state_path.exists():
                raise RuntimeError(
                    f"User artifacts for '{user_dir.name}' are missing state.json."
                )

            try:
                split = SplitPayload.model_validate(self._read_json_file(split_path))
            except (ValidationError, RuntimeError) as exc:
                raise RuntimeError(
                    f"User artifacts for '{user_dir.name}' have invalid splits.json: {exc}"
                ) from exc

            try:
                state = UserStatePayload.model_validate(self._read_json_file(state_path))
            except (ValidationError, RuntimeError) as exc:
                raise RuntimeError(
                    f"User artifacts for '{user_dir.name}' have invalid state.json: {exc}"
                ) from exc

            if not state.user_id:
                raise RuntimeError(
                    f"User artifacts for '{user_dir.name}' have an empty state.user_id."
                )
            if state.user_id in loaded:
                raise RuntimeError(
                    f"Duplicate state.user_id '{state.user_id}' encountered in users/ directory."
                )

            loaded[state.user_id] = _LoadedUserArtifacts(split=split, state=state)

        return loaded, invalid

    def _select_user_ids(
        self,
        *,
        loaded_users: Mapping[str, _LoadedUserArtifacts],
        user_ids: Optional[Sequence[str]],
        strong_user_limit: Optional[int],
    ) -> Tuple[str, ...]:
        if strong_user_limit is not None and strong_user_limit <= 0:
            raise RuntimeError("strong_user_limit must be > 0 when provided.")

        selected: list[str]
        if user_ids:
            selected = []
            missing: list[str] = []
            for requested in user_ids:
                normalized = str(requested).strip()
                if not normalized:
                    continue
                if normalized in loaded_users:
                    selected.append(normalized)
                else:
                    missing.append(normalized)
            if missing:
                raise RuntimeError(
                    "Requested user_ids were not found in valid persistent-training artifacts: "
                    + ", ".join(sorted(set(missing)))
                )
        else:
            selected = sorted(loaded_users.keys())

        if strong_user_limit is not None:
            selected = selected[: int(strong_user_limit)]
        return tuple(selected)

    def _resolve_user_spec(
        self,
        *,
        user_id: str,
        loaded: _LoadedUserArtifacts,
        max_bets_per_user: Optional[int],
        training_time_seconds: float,
    ) -> UserEvaluationSpec:
        if max_bets_per_user is not None and max_bets_per_user <= 0:
            raise RuntimeError("max_bets_per_user must be > 0 when provided.")

        split = loaded.split
        state = loaded.state
        if not isinstance(state.checkpoint_meta, Mapping) or not state.checkpoint_meta:
            raise RuntimeError(
                f"User '{user_id}' is missing checkpoint_meta; persistent_experiment requires checkpoint metadata."
            )

        checkpoint_tag: str
        checkpoint_tag = self._resolve_best_checkpoint(
            user_id=user_id,
            state=state,
        )
        selected_epoch_index = self._checkpoint_epoch_index(
            user_id=user_id,
            checkpoint_tag=checkpoint_tag,
        )

        split_test_ids = [str(bet_id) for bet_id in split.test_ids]
        if max_bets_per_user is not None:
            split_test_ids = split_test_ids[: int(max_bets_per_user)]
        if not split_test_ids:
            raise RuntimeError(
                f"User '{user_id}' has no test ids available after applying max_bets_per_user."
            )

        return UserEvaluationSpec(
            user_id=user_id,
            test_ids=tuple(split_test_ids),
            checkpoint_tag=checkpoint_tag,
            selected_epoch_index=selected_epoch_index,
            lambda_value=1.0,
            checkpoint_selection_reason="baked",
            split_test_count=len(split.test_ids),
            test_count_after_limit=len(split_test_ids),
            training_token_usage=self._checkpoint_training_token_usage(
                user_id=user_id,
                checkpoint_meta=state.checkpoint_meta,
            ),
            training_time_seconds=training_time_seconds,
        )

    def _resolve_best_checkpoint(
        self,
        *,
        user_id: str,
        state: UserStatePayload,
    ) -> str:
        if state.epochs_completed <= 0:
            raise RuntimeError(
                f"User '{user_id}' has epochs_completed={state.epochs_completed}; cannot resolve best checkpoint."
            )
        if state.best_epoch is None:
            raise RuntimeError(
                f"User '{user_id}' has no best_epoch in state; cannot resolve best checkpoint."
            )
        try:
            best_epoch = int(state.best_epoch)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"User '{user_id}' has invalid best_epoch='{state.best_epoch}'; cannot resolve best checkpoint."
            ) from exc
        if best_epoch <= 0:
            raise RuntimeError(
                f"User '{user_id}' has non-positive best_epoch={best_epoch}; cannot resolve best checkpoint."
            )

        expected_tag = f"best_epoch_{best_epoch}"
        best_meta = state.checkpoint_meta.get("best")
        if isinstance(best_meta, Mapping):
            tag_from_meta = self._checkpoint_tag_from_meta(
                user_id=user_id,
                checkpoint_meta=state.checkpoint_meta,
                key="best",
            )
            if tag_from_meta != expected_tag:
                raise RuntimeError(
                    f"User '{user_id}' best checkpoint metadata mismatch: expected '{expected_tag}', got '{tag_from_meta}'."
                )

        return expected_tag

    @staticmethod
    def _checkpoint_tag_from_meta(
        *,
        user_id: str,
        checkpoint_meta: Mapping[str, Any],
        key: str,
    ) -> str:
        entry = checkpoint_meta.get(key)
        if not isinstance(entry, Mapping):
            raise RuntimeError(
                f"User '{user_id}' is missing checkpoint_meta['{key}']; cannot resolve checkpoint."
            )
        tag = entry.get("tag")
        if not isinstance(tag, str) or not tag.strip():
            raise RuntimeError(
                f"User '{user_id}' has invalid checkpoint_meta['{key}']['tag']; cannot resolve checkpoint."
            )
        return tag.strip()

    @staticmethod
    def _checkpoint_validation_lambda(
        *,
        user_id: str,
        checkpoint_meta: Mapping[str, Any],
    ) -> float:
        validation = checkpoint_meta.get("validation")
        if not isinstance(validation, Mapping):
            raise RuntimeError(
                f"User '{user_id}' is missing checkpoint_meta['validation']; cannot resolve lambda."
            )

        lambda_raw = validation.get("lambda_star")
        if not isinstance(lambda_raw, (str, int, float)):
            raise RuntimeError(
                f"User '{user_id}' has invalid checkpoint_meta['validation']['lambda_star']; cannot resolve lambda."
            )
        try:
            lambda_value = float(lambda_raw)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"User '{user_id}' has invalid checkpoint_meta['validation']['lambda_star']; cannot resolve lambda."
            ) from exc
        return lambda_value

    @staticmethod
    def _coerce_nonnegative_int(value: Any) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return 0
        return max(0, parsed)

    @staticmethod
    def _coerce_nonnegative_float(value: Any, *, field_name: str) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{field_name} must be a numeric value.") from exc
        if not math.isfinite(parsed):
            raise RuntimeError(f"{field_name} must be finite.")
        if parsed < 0:
            raise RuntimeError(f"{field_name} must be non-negative.")
        return float(parsed)

    @classmethod
    def _resolve_user_training_time_seconds(
        cls,
        *,
        user_id: str,
        users_payload: Mapping[str, Any],
    ) -> float:
        user_summary = users_payload.get(user_id)
        if not isinstance(user_summary, Mapping):
            raise RuntimeError(
                f"run_summary.users['{user_id}'] is missing or not an object; cannot resolve training time."
            )
        if "total_training_seconds" not in user_summary:
            raise RuntimeError(
                f"run_summary.users['{user_id}'].total_training_seconds is missing."
            )
        return cls._coerce_nonnegative_float(
            user_summary.get("total_training_seconds"),
            field_name=f"run_summary.users['{user_id}'].total_training_seconds",
        )

    @classmethod
    def _checkpoint_training_token_usage(
        cls,
        *,
        user_id: str,
        checkpoint_meta: Mapping[str, Any],
    ) -> Dict[str, int]:
        raw_usage = checkpoint_meta.get("training_token_usage")
        if raw_usage is None:
            return {}
        if not isinstance(raw_usage, Mapping):
            raise RuntimeError(
                f"User '{user_id}' has invalid checkpoint_meta['training_token_usage']; expected object."
            )

        input_tokens = cls._coerce_nonnegative_int(raw_usage.get("input_tokens"))
        output_tokens = cls._coerce_nonnegative_int(raw_usage.get("output_tokens"))
        total_tokens = cls._coerce_nonnegative_int(raw_usage.get("total_tokens"))
        calls = cls._coerce_nonnegative_int(raw_usage.get("calls"))
        if total_tokens <= 0:
            total_tokens = input_tokens + output_tokens

        payload: Dict[str, int] = {"total_tokens": int(total_tokens)}
        if input_tokens > 0:
            payload["input_tokens"] = int(input_tokens)
        if output_tokens > 0:
            payload["output_tokens"] = int(output_tokens)
        if calls > 0:
            payload["calls"] = int(calls)
        return payload

    @staticmethod
    def _checkpoint_epoch_index(
        *,
        user_id: str,
        checkpoint_tag: str,
    ) -> int:
        match = re.search(r"_epoch_(\d+)$", checkpoint_tag.strip())
        if match is None:
            raise RuntimeError(
                f"User '{user_id}' checkpoint tag '{checkpoint_tag}' does not encode an epoch index."
            )
        try:
            return int(match.group(1))
        except ValueError as exc:
            raise RuntimeError(
                f"User '{user_id}' checkpoint tag '{checkpoint_tag}' has an invalid epoch index."
            ) from exc

    @staticmethod
    def _read_json_file(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Failed to read JSON file '{path}': {exc}") from exc


__all__ = [
    "ArtifactDiscoveryResult",
    "PersistentArtifactReader",
    "SplitPayload",
    "UserEvaluationSpec",
    "UserStatePayload",
]
