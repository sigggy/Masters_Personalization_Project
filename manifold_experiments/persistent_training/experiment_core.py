from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy.orm import Session

from manifold_common.models import UserClean as UserModel
from manifold_common.models.context_m import LLMAnswer
from manifold_experiments.common.context import (
    get_user_context,
    get_user_ground_truth,
)
from manifold_experiments.common.loss import exact_match_accuracy
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient
from manifold_experiments.main_experiment.prompt import Prompt
from manifold_experiments.persistent_experiment.token_usage import (
    add_train_token_usage_totals as _add_token_usage_totals,
    checkpoint_meta_train_token_usage as _checkpoint_meta_train_token_usage,
    empty_train_token_usage_totals as _empty_token_usage_totals,
    finalize_train_token_usage_totals as _finalize_token_usage_totals,
    normalize_train_token_usage as _normalize_token_usage,
)

from .artifact_store import PersistentArtifactStore
from .db_helpers import (
    EpochCompletion,
    StrongestUserState,
    count_available_users,
    complete_epoch_and_unlock,
    deactivate_ineligible_user,
    get_user_activity_snapshot,
    list_active_user_ids,
    lock_next_user,
    lock_user,
    set_user_validating,
    unlock_with_error,
)
from .split_helpers import (
    SplitPlan,
    ValidationExample,
    build_validation_examples,
    get_or_create_split_plan,
)
from .tensorboard_logger import PersistentTensorboardLogger


def _utcnow_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _coerce_nonnegative_int(value: Any, *, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{field_name} must be an integer.") from exc
    if parsed < 0:
        raise RuntimeError(f"{field_name} must be non-negative.")
    return int(parsed)


def _coerce_nonnegative_float(value: Any, *, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{field_name} must be numeric.") from exc
    if parsed < 0.0:
        raise RuntimeError(f"{field_name} must be non-negative.")
    return float(parsed)


def _build_initial_run_summary(
    *,
    artifacts: PersistentArtifactStore,
    run_mode: str,
) -> Dict[str, Any]:
    created_at = _utcnow_iso()
    summary: Dict[str, Any] = {
        "run_id": artifacts.run_id,
        "created_at": created_at,
        "started_at": created_at,
        "ended_at": None,
        "failure_count": 0,
        "total_training_seconds": 0.0,
        "run_mode": run_mode,
        "updated_at": created_at,
        "users": {},
    }
    existing_summary = artifacts.read_run_summary()
    if existing_summary is None:
        return summary

    existing_users = existing_summary.get("users", {})
    if not isinstance(existing_users, Mapping):
        raise RuntimeError("Existing run_summary.json must contain a 'users' object.")
    normalized_users: Dict[str, Dict[str, Any]] = {}
    for user_id, entry in existing_users.items():
        if not isinstance(user_id, str) or not user_id.strip():
            raise RuntimeError("Existing run_summary.json contains an invalid user id.")
        if not isinstance(entry, Mapping):
            raise RuntimeError(
                f"Existing run_summary.json user entry for '{user_id}' must be an object."
            )
        normalized_users[user_id] = dict(entry)

    existing_run_mode = existing_summary.get("run_mode")
    if isinstance(existing_run_mode, str) and existing_run_mode and existing_run_mode != run_mode:
        raise RuntimeError(
            "Persistent training run directory already contains a run_summary.json with "
            f"run_mode='{existing_run_mode}', but the current run expects '{run_mode}'. "
            "Use a new run_name/log_dir when training mode changes."
        )

    existing_run_id = existing_summary.get("run_id")
    if isinstance(existing_run_id, str) and existing_run_id.strip():
        summary["run_id"] = existing_run_id
    existing_created_at = existing_summary.get("created_at")
    if isinstance(existing_created_at, str) and existing_created_at.strip():
        summary["created_at"] = existing_created_at
    existing_started_at = existing_summary.get("started_at")
    if isinstance(existing_started_at, str) and existing_started_at.strip():
        summary["started_at"] = existing_started_at

    summary["failure_count"] = _coerce_nonnegative_int(
        existing_summary.get("failure_count", 0),
        field_name="run_summary.failure_count",
    )
    summary["total_training_seconds"] = _coerce_nonnegative_float(
        existing_summary.get("total_training_seconds", 0.0),
        field_name="run_summary.total_training_seconds",
    )
    summary["users"] = normalized_users

    existing_budget = existing_summary.get("budget")
    if isinstance(existing_budget, Mapping):
        summary["budget"] = dict(existing_budget)
    summary["updated_at"] = created_at
    return summary


@dataclass
class PersistentTrainingConfig:
    strong_user_limit: int = 16
    max_bets_per_user: Optional[int] = 13000
    top_k_contexts: int = 5
    total_context_token_budget: int = 3400
    max_comment_chars: int = 900
    allowed_outcome_types: Tuple[str, ...] = ("BINARY", "MULTIPLE_CHOICE")
    train_split_ratio: float = 0.59
    val_split_ratio: float = 0.26
    worker_count: int = 4
    lambda_grid: Tuple[float, ...] = (0.0, 0.33, .66, 1.0)
    deterministic_validation: bool = True
    lambda_train_value: float = 1.0
    val_batch_size: int = 24
    early_stopping_patience: Optional[int] = 3
    ema_alpha: float = 0.3
    ema_min_scale: float = 0.1
    ema_history_limit: int = 10
    ema_convergence_window: int = 3
    ema_convergence_threshold: float = 0.05
    epochs_per_user: Optional[int] = 4
    run_name: Optional[str] = "persistent-training"
    notes: Optional[str] = "Lets ride (train)"
    tensorboard_enabled: bool = True
    tensorboard_flush_secs: int = 10
    tensorboard_log_subdir: str = "tensorboard"

    def to_manifest(self) -> Dict[str, Any]:
        payload = asdict(self)  # type: ignore
        payload["allowed_outcome_types"] = list(self.allowed_outcome_types)
        payload["lambda_grid"] = list(self.lambda_grid)
        return payload


@dataclass
class EpochContext:
    user_id: str
    worker_id: str
    adapter_id: str
    state_before: StrongestUserState
    epochs_completed_before: int
    user: Optional[UserModel] = None
    split_plan: Optional[SplitPlan] = None
    validation_examples: Tuple[ValidationExample, ...] = ()
    epoch_index: Optional[int] = None
    lambda_metrics: Dict[float, float] = field(default_factory=dict)
    lambda_star: Optional[float] = None
    val_star: Optional[float] = None
    ema_lambda_previous: float = 1.0
    ema_lambda: float = 1.0
    safe_bake_scale: float = 1.0
    lambda_history_tail: Tuple[float, ...] = ()
    ema_converged: bool = False
    requested_deactivation_reason: Optional[str] = None
    bake_response: Dict[str, Any] = field(default_factory=dict)
    improved: Optional[bool] = None
    phase: Optional[str] = None
    phase_timestamps: Dict[str, Dict[str, str]] = field(default_factory=dict)
    phase_durations_seconds: Dict[str, float] = field(default_factory=dict)
    train_token_usage_epoch: Dict[str, int] = field(default_factory=_empty_token_usage_totals)
    checkpoint_tags_written: Tuple[str, ...] = ()
    checkpoint_meta: Dict[str, Any] = field(default_factory=dict)

    def require_user(self) -> UserModel:
        if self.user is None:
            raise RuntimeError("Epoch setup invariant violated: user is not loaded.")
        return self.user

    def require_split_plan(self) -> SplitPlan:
        if self.split_plan is None:
            raise RuntimeError("Epoch setup invariant violated: split plan is not loaded.")
        return self.split_plan

    def require_epoch_index(self) -> int:
        if self.epoch_index is None:
            raise RuntimeError("Epoch setup invariant violated: epoch index is not initialized.")
        return self.epoch_index

    def require_validation_examples(self) -> Tuple[ValidationExample, ...]:
        if not self.validation_examples:
            raise RuntimeError(
                "Epoch validation invariant violated: no validation examples available."
            )
        return self.validation_examples

    def require_lambda_star(self) -> float:
        if self.lambda_star is None:
            raise RuntimeError(
                "Epoch validate invariant violated: lambda_star was not computed."
            )
        return self.lambda_star

    def require_val_star(self) -> float:
        if self.val_star is None:
            raise RuntimeError("Epoch validate invariant violated: val_star was not computed.")
        return self.val_star

    def require_improved(self) -> bool:
        if self.improved is None:
            raise RuntimeError("Epoch validate invariant violated: improved flag was not computed.")
        return self.improved


class PersistentTrainingRunner:
    def __init__(
        self,
        *,
        session_factory,
        clients: Sequence[GPUWorkerClient],
        config: PersistentTrainingConfig,
        artifacts: PersistentArtifactStore,
        tensorboard_logger: Optional[PersistentTensorboardLogger] = None,
    ) -> None:
        if len(clients) < config.worker_count:
            raise RuntimeError(
                f"Expected at least {config.worker_count} GPU workers; got {len(clients)}."
            )
        if config.epochs_per_user is not None and config.epochs_per_user < 0:
            raise RuntimeError("epochs_per_user must be >= 0 when provided.")
        if config.val_batch_size < 1:
            raise RuntimeError("val_batch_size must be >= 1.")
        if config.early_stopping_patience is not None and config.early_stopping_patience < 1:
            raise RuntimeError("early_stopping_patience must be >= 1 when provided.")
        if not (0.0 < float(config.ema_alpha) <= 1.0):
            raise RuntimeError("ema_alpha must be in the range (0, 1].")
        if float(config.ema_min_scale) <= 0.0:
            raise RuntimeError("ema_min_scale must be > 0.")
        if int(config.ema_history_limit) < 1:
            raise RuntimeError("ema_history_limit must be >= 1.")
        if int(config.ema_convergence_window) < 2:
            raise RuntimeError("ema_convergence_window must be >= 2.")
        if float(config.ema_convergence_threshold) < 0.0:
            raise RuntimeError("ema_convergence_threshold must be >= 0.")
        self._session_factory = session_factory
        self._clients = list(clients[: config.worker_count])
        self.config = config
        self.artifacts = artifacts
        self._allowed_outcomes: Set[str] = {
            value.upper() for value in config.allowed_outcome_types
        }
        self._tensorboard_logger = tensorboard_logger
        self._logger = logging.getLogger(__name__)
        self._lease_lock = threading.Lock()
        self._summary_lock = threading.Lock()
        self._run_mode = "budget" if config.epochs_per_user is not None else "forever"
        self._budget_remaining: Dict[str, int] = {}
        self._budget_in_flight: Set[str] = set()
        self._budget_queue: Deque[str] = deque()
        self._summary = _build_initial_run_summary(
            artifacts=artifacts,
            run_mode=self._run_mode,
        )

    def run(self) -> None:
        if self._run_mode == "budget":
            self._initialize_budget_plan()
        if self.artifacts.read_run_summary() is not None:
            self.artifacts.archive_run_summary_snapshot()
        self.artifacts.write_run_summary(self._summary)
        threads: list[threading.Thread] = []
        for idx, client in enumerate(self._clients):
            thread = threading.Thread(
                target=self._worker_loop,
                args=(idx, client),
                daemon=True,
            )
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()

        with self._summary_lock:
            self._summary["ended_at"] = _utcnow_iso()
            self.artifacts.write_run_summary(self._summary)

    def _initialize_budget_plan(self) -> None:
        epochs_per_user = self.config.epochs_per_user
        if epochs_per_user is None:
            raise RuntimeError("Budget plan initialization requires epochs_per_user.")
        seed_session = self._session_factory()
        try:
            user_ids = list_active_user_ids(seed_session, limit=self.config.strong_user_limit)
        finally:
            seed_session.close()
        with self._lease_lock:
            self._budget_remaining = {user_id: int(epochs_per_user) for user_id in user_ids}
            self._budget_in_flight = set()
            self._budget_queue = deque(user_ids)
        with self._summary_lock:
            existing_budget = self._summary.get("budget", {})
            existing_user_ids = (
                [
                    str(value)
                    for value in existing_budget.get("user_ids", [])
                    if isinstance(value, str) and value.strip()
                ]
                if isinstance(existing_budget, Mapping)
                else []
            )
            self._summary["budget"] = {
                "epochs_per_user": int(epochs_per_user),
                "user_ids": sorted(set(existing_user_ids) | set(user_ids)),
            }

    def _worker_loop(self, worker_idx: int, client: GPUWorkerClient) -> None:
        worker_id = f"persistent-worker-{worker_idx}"
        session = self._session_factory()
        while True:
            lease = self._acquire_lease(session=session, worker_id=worker_id)
            if lease is None:
                break
            adapter_id = f"user-{lease.user_id}"
            self._logger.info(
                "phase=lease event=acquired worker_id=%s user_id=%s epoch_index=%s",
                worker_id,
                lease.user_id,
                lease.epochs_completed + 1,
            )
            succeeded = False
            try:
                self._run_single_epoch(
                    session=session,
                    client=client,
                    worker_id=worker_id,
                    adapter_id=adapter_id,
                    state=lease,
                )
                succeeded = True
                self._logger.info(
                    "phase=lease event=completed worker_id=%s user_id=%s epoch_index=%s",
                    worker_id,
                    lease.user_id,
                    lease.epochs_completed + 1,
                )
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self._logger.exception(
                    "phase=worker_loop event=user_failed worker_id=%s user_id=%s epoch_index=%s error=%s",
                    worker_id,
                    lease.user_id,
                    lease.epochs_completed + 1,
                    message,
                )
                try:
                    failed = unlock_with_error(
                        session,
                        user_id=lease.user_id,
                        worker_id=worker_id,
                        error_message=message,
                    )
                    available_users = count_available_users(session)
                    self._logger.info(
                        "phase=worker_loop event=error_unlocked worker_id=%s user_id=%s epoch_index=%s available_users=%s",
                        worker_id,
                        lease.user_id,
                        lease.epochs_completed + 1,
                        available_users,
                    )
                    self._write_user_state(failed)
                except Exception:
                    self._logger.exception(
                        "phase=worker_loop event=unlock_failed worker_id=%s user_id=%s epoch_index=%s",
                        worker_id,
                        lease.user_id,
                        lease.epochs_completed + 1,
                    )
                self._record_failure(
                    user_id=lease.user_id,
                    message=message,
                    epoch_index=lease.epochs_completed + 1,
                )
            finally:
                self._complete_lease(user_id=lease.user_id, succeeded=succeeded)
                self._cleanup_worker_state(
                    session=session,
                    client=client,
                    worker_id=worker_id,
                    adapter_id=adapter_id,
                    user_id=lease.user_id,
                )
        session.close()

    def _acquire_lease(
        self,
        *,
        session: Session,
        worker_id: str,
    ) -> Optional[StrongestUserState]:
        if self._run_mode == "forever":
            return lock_next_user(session, worker_id=worker_id)

        while True:
            candidate_user_id: Optional[str] = None
            with self._lease_lock:
                queue_size = len(self._budget_queue)
                for _ in range(queue_size):
                    user_id = self._budget_queue[0]
                    self._budget_queue.rotate(-1)
                    if self._budget_remaining.get(user_id, 0) <= 0:
                        continue
                    if user_id in self._budget_in_flight:
                        continue
                    candidate_user_id = user_id
                    self._budget_in_flight.add(user_id)
                    break
            if candidate_user_id is None:
                return None

            lease = lock_user(
                session,
                user_id=candidate_user_id,
                worker_id=worker_id,
            )
            if lease is not None:
                return lease

            deactivated = deactivate_ineligible_user(
                session,
                user_id=candidate_user_id,
                early_stopping_patience=self.config.early_stopping_patience,
            )
            if deactivated:
                self._logger.info(
                    "phase=lease event=budget_user_deactivated worker_id=%s user_id=%s",
                    worker_id,
                    candidate_user_id,
                )
                with self._lease_lock:
                    self._budget_in_flight.discard(candidate_user_id)
                    self._budget_remaining[candidate_user_id] = 0
                continue

            activity = get_user_activity_snapshot(
                session,
                user_id=candidate_user_id,
            )
            if activity is None or not activity.is_active:
                self._logger.info(
                    "phase=lease event=budget_user_retired worker_id=%s user_id=%s",
                    worker_id,
                    candidate_user_id,
                )
                with self._lease_lock:
                    self._budget_in_flight.discard(candidate_user_id)
                    self._budget_remaining[candidate_user_id] = 0
                continue

            self._logger.warning(
                "phase=lease event=budget_user_unavailable worker_id=%s user_id=%s",
                worker_id,
                candidate_user_id,
            )
            with self._lease_lock:
                self._budget_in_flight.discard(candidate_user_id)
            # Budget-mode lock misses can be transient (e.g., external worker lock).
            # Requeue and retry instead of permanently dropping the user.
            time.sleep(0.25)

    def _complete_lease(self, *, user_id: str, succeeded: bool) -> None:
        if self._run_mode == "forever":
            return
        with self._lease_lock:
            self._budget_in_flight.discard(user_id)
            if not succeeded:
                return
            remaining = self._budget_remaining.get(user_id, 0)
            if remaining <= 0:
                return
            self._budget_remaining[user_id] = remaining - 1

    def _cleanup_worker_state(
        self,
        *,
        session: Session,
        client: GPUWorkerClient,
        worker_id: str,
        adapter_id: str,
        user_id: str,
    ) -> None:
        try:
            client.set_lora_scale(
                adapter_id=adapter_id,
                lambda_value=self.config.lambda_train_value,
            )
        except Exception:
            self._logger.warning(
                "phase=cleanup event=reset_lambda_failed worker_id=%s user_id=%s adapter_id=%s",
                worker_id,
                user_id,
                adapter_id,
            )
        try:
            client.clear_adapter(adapter_id)
        except Exception:
            self._logger.warning(
                "phase=cleanup event=clear_adapter_failed worker_id=%s user_id=%s adapter_id=%s",
                worker_id,
                user_id,
                adapter_id,
            )
        try:
            session.rollback()
        except Exception:
            self._logger.warning(
                "phase=cleanup event=session_rollback_failed worker_id=%s user_id=%s adapter_id=%s",
                worker_id,
                user_id,
                adapter_id,
            )

    def _run_single_epoch(
        self,
        *,
        session: Session,
        client: GPUWorkerClient,
        worker_id: str,
        adapter_id: str,
        state: StrongestUserState,
    ) -> None:
        ctx = EpochContext(
            user_id=state.user_id,
            worker_id=worker_id,
            adapter_id=adapter_id,
            state_before=state,
            epochs_completed_before=state.epochs_completed,
        )
        self._write_user_state(state)
        try:
            self._run_phase(
                ctx=ctx,
                phase="setup",
                fn=lambda: self._phase_setup(session=session, client=client, ctx=ctx),
            )
            self._run_phase(
                ctx=ctx,
                phase="train",
                fn=lambda: self._phase_train(session=session, client=client, ctx=ctx),
            )
            self._run_phase(
                ctx=ctx,
                phase="validate",
                fn=lambda: self._phase_validate(session=session, client=client, ctx=ctx),
            )
            self._run_phase(
                ctx=ctx,
                phase="persist",
                fn=lambda: self._phase_persist(client=client, ctx=ctx),
            )
            self._run_phase(
                ctx=ctx,
                phase="finalize",
                fn=lambda: self._phase_finalize(session=session, ctx=ctx),
            )
        except Exception:
            self._logger.exception(
                "phase=%s event=error worker_id=%s user_id=%s epoch_index=%s",
                ctx.phase or "unknown",
                ctx.worker_id,
                ctx.user_id,
                self._epoch_index_for_log(ctx),
            )
            raise

    def _epoch_index_for_log(self, ctx: EpochContext) -> int:
        if ctx.epoch_index is not None:
            return int(ctx.epoch_index)
        return int(ctx.epochs_completed_before) + 1

    def _run_phase(
        self,
        *,
        ctx: EpochContext,
        phase: str,
        fn: Callable[[], None],
    ) -> None:
        ctx.phase = phase
        started_at = _utcnow_iso()
        phase_started_at = time.monotonic()
        timestamps = ctx.phase_timestamps.setdefault(phase, {})
        timestamps["started_at"] = started_at
        self._logger.info(
            "phase=%s event=start worker_id=%s user_id=%s epoch_index=%s",
            phase,
            ctx.worker_id,
            ctx.user_id,
            self._epoch_index_for_log(ctx),
        )
        try:
            fn()
        except Exception as exc:
            timestamps["failed_at"] = _utcnow_iso()
            duration_seconds = time.monotonic() - phase_started_at
            ctx.phase_durations_seconds[phase] = duration_seconds
            if self._tensorboard_logger is not None:
                try:
                    self._tensorboard_logger.log_phase_duration(
                        user_id=ctx.user_id,
                        epoch_index=self._epoch_index_for_log(ctx),
                        phase=phase,
                        duration_seconds=duration_seconds,
                    )
                except Exception as log_exc:
                    self._logger.warning(
                        "phase=tensorboard event=phase_log_failed user_id=%s epoch_index=%s phase=%s error=%s",
                        ctx.user_id,
                        self._epoch_index_for_log(ctx),
                        phase,
                        f"{type(log_exc).__name__}: {log_exc}",
                    )
            self._logger.exception(
                "phase=%s event=failed worker_id=%s user_id=%s epoch_index=%s error=%s",
                phase,
                ctx.worker_id,
                ctx.user_id,
                self._epoch_index_for_log(ctx),
                f"{type(exc).__name__}: {exc}",
            )
            raise
        timestamps["completed_at"] = _utcnow_iso()
        duration_seconds = time.monotonic() - phase_started_at
        ctx.phase_durations_seconds[phase] = duration_seconds
        if self._tensorboard_logger is not None:
            try:
                self._tensorboard_logger.log_phase_duration(
                    user_id=ctx.user_id,
                    epoch_index=self._epoch_index_for_log(ctx),
                    phase=phase,
                    duration_seconds=duration_seconds,
                )
            except Exception as log_exc:
                self._logger.warning(
                    "phase=tensorboard event=phase_log_failed user_id=%s epoch_index=%s phase=%s error=%s",
                    ctx.user_id,
                    self._epoch_index_for_log(ctx),
                    phase,
                    f"{type(log_exc).__name__}: {log_exc}",
                )
        self._logger.info(
            "phase=%s event=done worker_id=%s user_id=%s epoch_index=%s",
            phase,
            ctx.worker_id,
            ctx.user_id,
            self._epoch_index_for_log(ctx),
        )

    def _phase_setup(
        self,
        *,
        session: Session,
        client: GPUWorkerClient,
        ctx: EpochContext,
    ) -> None:
        ctx.epoch_index = ctx.epochs_completed_before + 1
        ctx.user = get_user_context(session, ctx.user_id)
        ctx.split_plan = get_or_create_split_plan(
            session=session,
            user_id=ctx.user.id,
            artifacts=self.artifacts,
            max_bets_per_user=self.config.max_bets_per_user,
            train_split_ratio=self.config.train_split_ratio,
            val_split_ratio=self.config.val_split_ratio,
            allowed_outcomes=self._allowed_outcomes,
        )
        self._prepare_adapter(client=client, ctx=ctx)

    def _prepare_adapter(
        self,
        *,
        client: GPUWorkerClient,
        ctx: EpochContext,
    ) -> None:
        # Always initialize adapter slot first; some PEFT/server implementations
        # require an active adapter handle before checkpoint load.
        client.init_adapter(ctx.adapter_id)
        if ctx.epochs_completed_before > 0:
            # TODO(server): current assumption is /load_adapter_checkpoint loads in-place.
            last_tag = f"last_epoch_{ctx.epochs_completed_before}"
            client.load_adapter_checkpoint(adapter_id=ctx.adapter_id, tag=last_tag)
        client.set_lora_scale(
            adapter_id=ctx.adapter_id,
            lambda_value=self.config.lambda_train_value,
        )

    def _phase_train(
        self,
        *,
        session: Session,
        client: GPUWorkerClient,
        ctx: EpochContext,
    ) -> None:
        user = ctx.require_user()
        split_plan = ctx.require_split_plan()
        fallback_budget = self._fallback_budget()
        train_token_usage = _empty_token_usage_totals()
        for bet, contract in split_plan.train_examples:
            prompt_builder = Prompt(
                session,
                max_comment_chars=self.config.max_comment_chars,
                context_token_budget=self.config.total_context_token_budget,
            )
            prompt, fallback_prompt = prompt_builder.build_with_context(
                user=user,
                contract=contract,
                before_time=bet.created_time,
                top_k=self.config.top_k_contexts,
                allowed_outcomes=self._allowed_outcomes,
                fallback_budget=fallback_budget,
            )
            ground_truth, _, _ = get_user_ground_truth(session, bet.id)
            ground_truth_payload = json.dumps(
                {"predicted_outcome": ground_truth.answer_text},
                ensure_ascii=False,
            )
            response = client.train_step(
                prompt=prompt,
                fallback_prompt=fallback_prompt,
                ground_truth=ground_truth_payload,
                adapter_id=ctx.adapter_id,
            )
            token_usage = _normalize_token_usage(response.get("token_usage"))
            if token_usage is None:
                raise RuntimeError(
                    "Training invariant violated: /train_step must return token_usage payload."
                )
            _add_token_usage_totals(train_token_usage, token_usage)
        ctx.train_token_usage_epoch = _finalize_token_usage_totals(train_token_usage)

    def _phase_validate(
        self,
        *,
        session: Session,
        client: GPUWorkerClient,
        ctx: EpochContext,
    ) -> None:
        set_user_validating(
            session=session,
            user_id=ctx.user_id,
            worker_id=ctx.worker_id,
        )
        ctx.validation_examples = build_validation_examples(
            session=session,
            user=ctx.require_user(),
            split_plan=ctx.require_split_plan(),
            max_comment_chars=self.config.max_comment_chars,
            total_context_token_budget=self.config.total_context_token_budget,
            top_k_contexts=self.config.top_k_contexts,
            allowed_outcomes=self._allowed_outcomes,
            fallback_budget=self._fallback_budget(),
        )
        validation_examples = ctx.require_validation_examples()
        val_batch_size = int(self.config.val_batch_size)
        validation_batches: list[tuple[Tuple[ValidationExample, ...], list[Dict[str, Any]]]] = []
        for offset in range(0, len(validation_examples), val_batch_size):
            batch_examples = validation_examples[offset : offset + val_batch_size]
            batch_items = [
                {
                    "item_id": example.bet_id,
                    "prompt": example.prompt,
                    "answer_choices": list(example.answer_choices),
                }
                for example in batch_examples
            ]
            validation_batches.append((batch_examples, batch_items))

        lambda_metrics: Dict[float, float] = {}
        for lambda_value in self.config.lambda_grid:
            client.set_lora_scale(
                adapter_id=ctx.adapter_id,
                lambda_value=float(lambda_value),
            )
            total_score = 0.0
            for batch_examples, batch_items in validation_batches:
                batch_responses = client.generate_batch(
                    items=batch_items,
                    adapter_id=ctx.adapter_id,
                    use_adapter=True,
                    deterministic=self.config.deterministic_validation,
                )
                if len(batch_responses) != len(batch_examples):
                    raise RuntimeError(
                        "Validation invariant violated: response batch size does not match request batch size."
                    )
                for example, resp in zip(batch_examples, batch_responses):
                    if str(resp.get("item_id")) != example.bet_id:
                        raise RuntimeError(
                            "Validation invariant violated: response item_id does not match requested bet_id."
                        )
                    answer = LLMAnswer(answer_text=str(resp.get("answer", "")))
                    total_score += exact_match_accuracy(example.ground_truth, answer)
            lambda_metrics[float(lambda_value)] = total_score / len(validation_examples)

        ctx.lambda_metrics = lambda_metrics
        best_lambda, best_metric = max(
            lambda_metrics.items(),
            key=lambda item: (item[1], item[0]),
        )
        ctx.lambda_star = float(best_lambda)
        ctx.val_star = float(best_metric)
        ctx.improved = self._would_improve(
            current_best=ctx.state_before.best_val_metric,
            current_best_lambda=ctx.state_before.best_lambda,
            val_metric=ctx.val_star,
            selected_lambda=ctx.lambda_star,
        )
        ema_state = self.artifacts.read_user_ema_state(ctx.user_id)
        ctx.ema_lambda_previous = float(ema_state.ema_lambda)
        ctx.ema_lambda = (float(self.config.ema_alpha) * ctx.lambda_star) + (
            (1.0 - float(self.config.ema_alpha)) * ctx.ema_lambda_previous
        )
        ctx.safe_bake_scale = max(float(self.config.ema_min_scale), float(ctx.ema_lambda))
        history_limit = max(
            int(self.config.ema_history_limit),
            int(self.config.ema_convergence_window),
        )
        history_tail = list(ema_state.lambda_history_tail)
        history_tail.append(float(ctx.ema_lambda))
        ctx.lambda_history_tail = tuple(history_tail[-history_limit:])
        ctx.ema_converged = self._has_ema_converged(
            history=ctx.lambda_history_tail,
            window=int(self.config.ema_convergence_window),
            threshold=float(self.config.ema_convergence_threshold),
        )
        ctx.requested_deactivation_reason = "ema_stop" if ctx.ema_converged else None
        split_plan = ctx.require_split_plan()
        if self._tensorboard_logger is not None:
            try:
                self._tensorboard_logger.log_epoch_validation(
                    user_id=ctx.user_id,
                    epoch_index=ctx.require_epoch_index(),
                    lambda_metrics=ctx.lambda_metrics,
                    lambda_star=ctx.lambda_star,
                    val_star=ctx.val_star,
                    train_count=len(split_plan.train_examples),
                    val_count=len(split_plan.val_examples),
                    improved=bool(ctx.improved),
                )
            except Exception as log_exc:
                self._logger.warning(
                    "phase=tensorboard event=validation_log_failed user_id=%s epoch_index=%s error=%s",
                    ctx.user_id,
                    ctx.require_epoch_index(),
                    f"{type(log_exc).__name__}: {log_exc}",
                )
        client.set_lora_scale(
            adapter_id=ctx.adapter_id,
            lambda_value=self.config.lambda_train_value,
        )
        ctx.bake_response = client.bake_lora_scale(
            adapter_id=ctx.adapter_id,
            scale=ctx.safe_bake_scale,
        )
        self._logger.info(
            "phase=validate event=bake_scale_applied worker_id=%s user_id=%s epoch_index=%s lambda_star=%s ema_lambda=%s safe_bake_scale=%s converged=%s",
            ctx.worker_id,
            ctx.user_id,
            ctx.require_epoch_index(),
            ctx.lambda_star,
            ctx.ema_lambda,
            ctx.safe_bake_scale,
            ctx.ema_converged,
        )

    def _phase_persist(
        self,
        *,
        client: GPUWorkerClient,
        ctx: EpochContext,
    ) -> None:
        lambda_star = ctx.require_lambda_star()
        val_star = ctx.require_val_star()
        epoch_index = ctx.require_epoch_index()
        last_tag = f"last_epoch_{epoch_index}"
        checkpoint_tags_written = [last_tag]

        # save(last) is required; epoch completion must not proceed if this fails.
        # TODO(server): endpoint names/response shape may evolve when worker persistence lands.
        save_last_resp = client.save_adapter_checkpoint(adapter_id=ctx.adapter_id, tag=last_tag)
        previous_state = self.artifacts.read_user_state(ctx.user_id) or {}
        previous_train_token_usage = _checkpoint_meta_train_token_usage(
            previous_state.get("checkpoint_meta")
        )
        total_train_token_usage = _empty_token_usage_totals()
        _add_token_usage_totals(total_train_token_usage, previous_train_token_usage)
        _add_token_usage_totals(total_train_token_usage, ctx.train_token_usage_epoch)
        checkpoint_meta: Dict[str, Any] = {
            "last": {"tag": last_tag, "saved_at": _utcnow_iso(), "response": save_last_resp},
            "checkpoint_tags_written": checkpoint_tags_written,
            "training_token_usage_epoch": dict(ctx.train_token_usage_epoch),
            "training_token_usage": _finalize_token_usage_totals(total_train_token_usage),
            "ema_lambda": float(ctx.ema_lambda),
            "safe_bake_scale": float(ctx.safe_bake_scale),
            "lambda_history_tail": [float(value) for value in ctx.lambda_history_tail],
            "requested_deactivation_reason": ctx.requested_deactivation_reason,
            "bake_response": dict(ctx.bake_response),
            "validation": {
                "epoch_index": epoch_index,
                "lambda_star": lambda_star,
                "val_star": val_star,
                "lambda_metrics": {
                    str(key): value for key, value in sorted(ctx.lambda_metrics.items())
                },
                "ema_lambda_previous": float(ctx.ema_lambda_previous),
                "ema_lambda": float(ctx.ema_lambda),
                "safe_bake_scale": float(ctx.safe_bake_scale),
                "ema_converged": bool(ctx.ema_converged),
            },
        }
        should_save_best = ctx.require_improved()
        if should_save_best:
            # When validation improves, best promotion must succeed or the epoch fails.
            best_tag = f"best_epoch_{epoch_index}"
            save_best_resp = client.save_adapter_checkpoint(
                adapter_id=ctx.adapter_id,
                tag=best_tag,
            )
            checkpoint_tags_written.append(best_tag)
            checkpoint_meta["best"] = {
                "tag": best_tag,
                "saved_at": _utcnow_iso(),
                "response": save_best_resp,
            }
        ctx.checkpoint_tags_written = tuple(checkpoint_tags_written)
        ctx.checkpoint_meta = checkpoint_meta

    def _phase_finalize(
        self,
        *,
        session: Session,
        ctx: EpochContext,
    ) -> None:
        completion = complete_epoch_and_unlock(
            session,
            user_id=ctx.user_id,
            worker_id=ctx.worker_id,
            epoch_completed=ctx.require_epoch_index(),
            val_metric=ctx.require_val_star(),
            selected_lambda=ctx.require_lambda_star(),
            early_stopping_patience=self.config.early_stopping_patience,
            deactivation_reason=ctx.requested_deactivation_reason,
        )
        available_users = count_available_users(session)
        self._logger.info(
            "phase=finalize event=epoch_unlocked worker_id=%s user_id=%s epoch_index=%s available_users=%s",
            ctx.worker_id,
            ctx.user_id,
            ctx.require_epoch_index(),
            available_users,
        )
        if not completion.state.is_active:
            self._logger.info(
                "phase=finalize event=user_inactive worker_id=%s user_id=%s epoch_index=%s reason=%s",
                ctx.worker_id,
                ctx.user_id,
                ctx.require_epoch_index(),
                completion.state.last_error,
            )
        self._write_user_state(completion.state, checkpoint_meta=ctx.checkpoint_meta)
        # Epoch artifact is written inside finalize, so stamp completion here first.
        ctx.phase_timestamps.setdefault("finalize", {})["completed_at"] = _utcnow_iso()
        self._write_epoch_artifact(ctx=ctx, completion=completion)

    def _write_epoch_artifact(
        self,
        *,
        ctx: EpochContext,
        completion: EpochCompletion,
    ) -> None:
        split_plan = ctx.require_split_plan()
        lambda_metrics = {str(key): value for key, value in sorted(ctx.lambda_metrics.items())}
        epoch_total_training_seconds = sum(
            float(duration) for duration in ctx.phase_durations_seconds.values()
        )
        payload = {
            "epoch_index": ctx.require_epoch_index(),
            "train_count": len(split_plan.train_examples),
            "val_count": len(split_plan.val_examples),
            "training_token_usage_epoch": dict(ctx.train_token_usage_epoch),
            "lambda_grid": [float(value) for value in self.config.lambda_grid],
            "lambda_metrics": lambda_metrics,
            "lambda_star": ctx.require_lambda_star(),
            "val_star": ctx.require_val_star(),
            "ema_lambda_previous": float(ctx.ema_lambda_previous),
            "ema_lambda": float(ctx.ema_lambda),
            "safe_bake_scale": float(ctx.safe_bake_scale),
            "lambda_history_tail": [float(value) for value in ctx.lambda_history_tail],
            "ema_converged": bool(ctx.ema_converged),
            "requested_deactivation_reason": ctx.requested_deactivation_reason,
            "bake_response": dict(ctx.bake_response),
            "improved": completion.improved,
            "checkpoint_tags_written": list(ctx.checkpoint_tags_written),
            "phase_timestamps": dict(ctx.phase_timestamps),
            "phase_durations_seconds": dict(ctx.phase_durations_seconds),
            "epoch_total_training_seconds": epoch_total_training_seconds,
            "updated_at": _utcnow_iso(),
        }
        self.artifacts.write_user_epoch(
            ctx.user_id,
            epoch_index=ctx.require_epoch_index(),
            payload=payload,
        )
        with self._summary_lock:
            previous_total = self._summary.get("total_training_seconds", 0.0)
            self._summary["total_training_seconds"] = float(previous_total) + float(
                epoch_total_training_seconds
            )
            user_entry = self._summary["users"].setdefault(ctx.user_id, {})
            previous_user_total = user_entry.get("total_training_seconds", 0.0)
            user_entry["total_training_seconds"] = float(previous_user_total) + float(
                epoch_total_training_seconds
            )
            user_entry["updated_at"] = _utcnow_iso()
            self._summary["updated_at"] = _utcnow_iso()
            self.artifacts.write_run_summary(self._summary)

    def _write_user_state(
        self,
        state: StrongestUserState,
        *,
        checkpoint_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        previous_state = self.artifacts.read_user_state(state.user_id) or {}
        payload = {
            "user_id": state.user_id,
            "epochs_completed": state.epochs_completed,
            "best_epoch": state.best_epoch,
            "best_val_metric": state.best_val_metric,
            "best_lambda": state.best_lambda,
            "status": state.status,
            "last_error": state.last_error,
            "updated_at": state.updated_at.isoformat(),
        }
        if checkpoint_meta is not None:
            payload["checkpoint_meta"] = dict(checkpoint_meta)
        elif isinstance(previous_state.get("checkpoint_meta"), dict):
            payload["checkpoint_meta"] = previous_state["checkpoint_meta"]
        self.artifacts.write_user_state(state.user_id, payload)
        with self._summary_lock:
            existing_entry = self._summary["users"].get(state.user_id, {})
            user_entry = dict(existing_entry)
            user_entry.update(
                {
                "best_epoch": state.best_epoch,
                "best_val_metric": state.best_val_metric,
                "best_lambda": state.best_lambda,
                "epochs_completed": state.epochs_completed,
                "status": state.status,
                "last_error": state.last_error,
                "updated_at": state.updated_at.isoformat(),
                }
            )
            if checkpoint_meta is not None:
                user_entry["checkpoint_meta"] = dict(checkpoint_meta)
            self._summary["users"][state.user_id] = user_entry
            self._summary["updated_at"] = _utcnow_iso()
            self.artifacts.write_run_summary(self._summary)

    def _record_failure(self, *, user_id: str, message: str, epoch_index: int) -> None:
        with self._summary_lock:
            self._summary["failure_count"] = int(self._summary["failure_count"]) + 1
            user_entry = self._summary["users"].setdefault(user_id, {})
            user_entry["last_error"] = message
            user_entry["updated_at"] = _utcnow_iso()
            self._summary["updated_at"] = _utcnow_iso()
            self.artifacts.write_run_summary(self._summary)
        if self._tensorboard_logger is None:
            return
        try:
            self._tensorboard_logger.log_failure(user_id=user_id, epoch_index=epoch_index)
        except Exception as log_exc:
            self._logger.warning(
                "phase=tensorboard event=failure_log_failed user_id=%s epoch_index=%s error=%s",
                user_id,
                epoch_index,
                f"{type(log_exc).__name__}: {log_exc}",
            )

    @staticmethod
    def _has_ema_converged(
        *,
        history: Sequence[float],
        window: int,
        threshold: float,
    ) -> bool:
        if len(history) < window:
            return False
        recent = history[-window:]
        return (max(recent) - min(recent)) < threshold

    def _fallback_budget(self) -> Optional[int]:
        fallback_budget = max(1, self.config.total_context_token_budget // 2)
        if fallback_budget >= self.config.total_context_token_budget:
            return None
        return fallback_budget

    @staticmethod
    def _would_improve(
        *,
        current_best: Optional[float],
        current_best_lambda: Optional[float],
        val_metric: float,
        selected_lambda: float,
    ) -> bool:
        if current_best is None:
            return True
        if val_metric > current_best:
            return True
        if abs(val_metric - current_best) <= 1e-12:
            if current_best_lambda is None:
                return True
            return selected_lambda > current_best_lambda
        return False


__all__ = [
    "PersistentTrainingConfig",
    "PersistentTrainingRunner",
]
