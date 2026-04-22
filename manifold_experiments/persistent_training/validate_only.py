"""Run only the persistent-training validation stage for GPU memory sweeps."""

from __future__ import annotations

import argparse
import math
import os
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence, Set, Tuple

from dotenv import load_dotenv
from sqlalchemy.orm import Session, sessionmaker

from manifold_experiments.common.context import create_session, get_user_context
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient

from .db_helpers import list_active_user_ids
from .split_helpers import SplitPlan, build_validation_examples, _build_split_plan


def _progress(message: str) -> None:
    print(f"[validate_only] {message}", flush=True)


def _require_env(key: str) -> str:
    value = os.getenv(key)
    if value is None or value == "":
        raise RuntimeError(f"{key} must be set in your .env before running validate_only.")
    return value


def _resolve_worker_host() -> str:
    hosts_raw = os.getenv("GPU_WORKER_HOSTS")
    if hosts_raw:
        hosts = [host.strip() for host in hosts_raw.split(",") if host.strip()]
        if not hosts:
            raise RuntimeError("GPU_WORKER_HOSTS must contain at least one host.")
        return hosts[0]
    return _require_env("GPU_WORKER_HOST")


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_lambda_grid(raw: str) -> tuple[float, ...]:
    values: list[float] = []
    for part in _parse_csv(raw):
        try:
            value = float(part)
        except ValueError as exc:
            raise RuntimeError(f"Invalid lambda value '{part}' in --lambda-grid.") from exc
        if not math.isfinite(value):
            raise RuntimeError("Lambda grid values must be finite.")
        if value < 0.0:
            raise RuntimeError("Lambda grid values must be >= 0.")
        values.append(value)
    if not values:
        raise RuntimeError("--lambda-grid must include at least one value.")
    return tuple(values)


@dataclass(frozen=True)
class ValidateOnlyConfig:
    strong_user_limit: int
    user_ids: tuple[str, ...]
    max_bets_per_user: Optional[int]
    top_k_contexts: int
    total_context_token_budget: int
    max_comment_chars: int
    allowed_outcome_types: tuple[str, ...]
    train_split_ratio: float
    val_split_ratio: float
    worker_count: int
    lambda_grid: tuple[float, ...]
    deterministic_validation: bool
    lambda_train_value: float
    val_batch_size: int
    max_validation_examples: Optional[int]

    def __post_init__(self) -> None:
        if self.strong_user_limit < 1:
            raise RuntimeError("strong_user_limit must be >= 1.")
        if self.worker_count < 1:
            raise RuntimeError("worker_count must be >= 1.")
        if self.val_batch_size < 1:
            raise RuntimeError("val_batch_size must be >= 1.")
        if not self.allowed_outcome_types:
            raise RuntimeError("allowed_outcome_types must not be empty.")
        if not self.lambda_grid:
            raise RuntimeError("lambda_grid must not be empty.")
        if self.train_split_ratio < 0.0 or self.train_split_ratio > 1.0:
            raise RuntimeError("train_split_ratio must be in [0, 1].")
        if self.val_split_ratio < 0.0 or self.val_split_ratio > 1.0:
            raise RuntimeError("val_split_ratio must be in [0, 1].")
        if self.train_split_ratio + self.val_split_ratio > 1.0:
            raise RuntimeError("train_split_ratio + val_split_ratio must be <= 1.")
        if not math.isfinite(self.lambda_train_value) or self.lambda_train_value < 0.0:
            raise RuntimeError("lambda_train_value must be finite and >= 0.")


def _fallback_budget(total_context_token_budget: int) -> Optional[int]:
    fallback = max(1, total_context_token_budget // 2)
    if fallback >= total_context_token_budget:
        return None
    return fallback


def _build_worker_clients(worker_count: int) -> list[GPUWorkerClient]:
    host = _resolve_worker_host()
    base_port_raw = _require_env("GPU_WORKER_BASE_PORT")
    try:
        base_port = int(base_port_raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("GPU_WORKER_BASE_PORT must be an integer.") from exc
    return [GPUWorkerClient(f"http://{host}:{base_port + i}") for i in range(worker_count)]


def _validation_batches_for_user(
    session: Session,
    *,
    user_id: str,
    config: ValidateOnlyConfig,
    allowed_outcomes: Set[str],
):
    _progress(f"user={user_id} phase=load_user_context")
    user = get_user_context(session, user_id)
    _progress(f"user={user_id} phase=build_split_plan")
    split_plan = _build_split_plan(
        session,
        user_id=user.id,
        max_bets_per_user=config.max_bets_per_user,
        train_split_ratio=config.train_split_ratio,
        val_split_ratio=config.val_split_ratio,
        allowed_outcomes=allowed_outcomes,
    )
    _progress(
        f"user={user_id} phase=split_ready train={len(split_plan.train_examples)} "
        f"val={len(split_plan.val_examples)} test={len(split_plan.test_examples)}"
    )
    effective_split_plan = split_plan
    if config.max_validation_examples is not None:
        max_examples = max(1, int(config.max_validation_examples))
        effective_split_plan = SplitPlan(
            train_examples=split_plan.train_examples,
            val_examples=tuple(split_plan.val_examples[:max_examples]),
            test_examples=split_plan.test_examples,
        )
        _progress(
            f"user={user_id} phase=cap_validation_examples "
            f"requested={max_examples} effective={len(effective_split_plan.val_examples)}"
        )
    val_pairs = tuple(effective_split_plan.val_examples)
    if not val_pairs:
        raise RuntimeError(f"No validation examples found for user '{user_id}'.")

    total_batches = math.ceil(len(val_pairs) / max(1, int(config.val_batch_size)))
    _progress(
        f"user={user_id} phase=validation_plan_ready "
        f"validation_examples={len(val_pairs)} batches={total_batches}"
    )

    for batch_index, offset in enumerate(
        range(0, len(val_pairs), int(config.val_batch_size)),
        start=1,
    ):
        batch_val_pairs = tuple(val_pairs[offset : offset + int(config.val_batch_size)])
        batch_split_plan = SplitPlan(
            train_examples=effective_split_plan.train_examples,
            val_examples=batch_val_pairs,
            test_examples=effective_split_plan.test_examples,
        )
        _progress(
            f"user={user_id} phase=build_validation_examples_batch "
            f"batch={batch_index}/{total_batches} size={len(batch_val_pairs)}"
        )
        validation_examples = build_validation_examples(
            session=session,
            user=user,
            split_plan=batch_split_plan,
            max_comment_chars=config.max_comment_chars,
            total_context_token_budget=config.total_context_token_budget,
            top_k_contexts=config.top_k_contexts,
            allowed_outcomes=allowed_outcomes,
            fallback_budget=_fallback_budget(config.total_context_token_budget),
        )
        _progress(
            f"user={user_id} phase=validation_batch_ready "
            f"batch={batch_index}/{total_batches} prompts={len(validation_examples)}"
        )
        batch_ids = tuple(example.bet_id for example in validation_examples)
        batch_items = [
            {
                "item_id": example.bet_id,
                "prompt": example.prompt,
                "answer_choices": list(example.answer_choices),
            }
            for example in validation_examples
        ]
        yield batch_index, total_batches, batch_ids, batch_items


def _run_user_validation(
    session: Session,
    *,
    client: GPUWorkerClient,
    user_id: str,
    config: ValidateOnlyConfig,
    allowed_outcomes: Set[str],
) -> tuple[int, int]:
    _progress(f"user={user_id} phase=prepare_validation_batches")
    adapter_id = f"validate-only-{user_id}"
    _progress(f"user={user_id} phase=init_adapter adapter_id={adapter_id}")
    client.init_adapter(adapter_id)
    total_items = 0
    total_calls = 0
    try:
        for batch_index, total_batches, batch_ids, batch_items in _validation_batches_for_user(
            session,
            user_id=user_id,
            config=config,
            allowed_outcomes=allowed_outcomes,
        ):
            total_items += len(batch_ids)
            for lambda_value in config.lambda_grid:
                _progress(
                    f"user={user_id} phase=validate "
                    f"batch={batch_index}/{total_batches} lambda={float(lambda_value)}"
                )
                client.set_lora_scale(adapter_id=adapter_id, lambda_value=float(lambda_value))
                responses = client.generate_batch(
                    items=batch_items,
                    adapter_id=adapter_id,
                    use_adapter=True,
                    deterministic=config.deterministic_validation,
                )
                total_calls += 1
                if len(responses) != len(batch_ids):
                    raise RuntimeError(
                        "Validation invariant violated: response batch size does not match request batch size."
                    )
                for expected_item_id, response in zip(batch_ids, responses):
                    if str(response.get("item_id")) != expected_item_id:
                        raise RuntimeError(
                            "Validation invariant violated: response item_id does not match request item_id."
                        )
        client.set_lora_scale(
            adapter_id=adapter_id,
            lambda_value=float(config.lambda_train_value),
        )
    finally:
        client.clear_adapter(adapter_id)

    return total_items, total_calls


def run_validate_only(config: ValidateOnlyConfig) -> None:
    load_dotenv()
    postgres_uri = os.getenv("POSTGRES_URI")
    if not postgres_uri:
        raise RuntimeError("POSTGRES_URI must be set before running validate_only.")

    clients = _build_worker_clients(config.worker_count)
    root_session = create_session(postgres_uri)
    session_factory = sessionmaker(
        bind=root_session.get_bind(),
        expire_on_commit=False,
        class_=Session,
    )

    try:
        if config.user_ids:
            user_ids = list(config.user_ids)
        else:
            user_ids = list_active_user_ids(root_session, limit=config.strong_user_limit)
        if not user_ids:
            raise RuntimeError("No users available for validate_only.")
    finally:
        root_session.close()

    queue_lock = threading.Lock()
    user_queue = deque(user_ids)
    stop_event = threading.Event()
    errors: list[str] = []
    errors_lock = threading.Lock()
    totals_lock = threading.Lock()
    total_users_processed = 0
    total_items_processed = 0
    total_batch_calls = 0
    allowed_outcomes = {value.upper() for value in config.allowed_outcome_types}
    _progress(
        "start "
        f"users={len(user_ids)} workers={min(len(clients), len(user_ids))} "
        f"val_batch_size={config.val_batch_size} "
        f"lambda_grid={list(config.lambda_grid)} "
        f"deterministic={config.deterministic_validation} "
        f"max_validation_examples={config.max_validation_examples}"
    )

    def _worker(worker_idx: int, client: GPUWorkerClient) -> None:
        nonlocal total_users_processed, total_items_processed, total_batch_calls
        session = session_factory()
        try:
            while not stop_event.is_set():
                with queue_lock:
                    if not user_queue:
                        return
                    user_id = user_queue.popleft()
                _progress(f"worker={worker_idx} user={user_id} phase=start")
                try:
                    items_processed, batch_calls = _run_user_validation(
                        session,
                        client=client,
                        user_id=user_id,
                        config=config,
                        allowed_outcomes=allowed_outcomes,
                    )
                except Exception as exc:
                    _progress(
                        f"worker={worker_idx} user={user_id} phase=error "
                        f"error={type(exc).__name__}: {exc}"
                    )
                    with errors_lock:
                        errors.append(
                            f"worker={worker_idx} user_id={user_id} error={type(exc).__name__}: {exc}"
                        )
                    stop_event.set()
                    return

                with totals_lock:
                    total_users_processed += 1
                    total_items_processed += int(items_processed)
                    total_batch_calls += int(batch_calls)
                _progress(
                    f"worker={worker_idx} user={user_id} phase=done "
                    f"validation_items={items_processed} generate_batch_calls={batch_calls}"
                )
        finally:
            session.close()

    worker_total = min(len(clients), len(user_ids))
    threads = [
        threading.Thread(target=_worker, args=(idx, clients[idx]), daemon=True)
        for idx in range(worker_total)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    if errors:
        raise RuntimeError(f"validate_only failed: {errors[0]}")

    print(
        (
            "validate_only complete: "
            f"users={total_users_processed} "
            f"validation_items={total_items_processed} "
            f"generate_batch_calls={total_batch_calls} "
            f"workers={worker_total} "
            f"val_batch_size={config.val_batch_size} "
            f"lambda_grid={list(config.lambda_grid)} "
            f"deterministic={config.deterministic_validation}"
        )
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run only persistent-training validation to stress GPU batch generation.",
    )
    parser.add_argument("--user-limit", type=int, default=16)
    parser.add_argument(
        "--user-ids",
        type=str,
        default="",
        help="Optional comma-separated user ids. When set, --user-limit is ignored.",
    )
    parser.add_argument("--worker-count", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument(
        "--lambda-grid",
        type=str,
        default="0.0,0.25,0.5,0.75,1.0",
        help="Comma-separated lambda values to evaluate.",
    )
    parser.add_argument(
        "--deterministic",
        dest="deterministic_validation",
        action="store_true",
        default=True,
        help="Force deterministic generation (same as persistent training default).",
    )
    parser.add_argument(
        "--stochastic",
        dest="deterministic_validation",
        action="store_false",
        help="Enable sampling during validation generation.",
    )
    parser.add_argument("--max-bets-per-user", type=int, default=12860)
    parser.add_argument("--top-k-contexts", type=int, default=5)
    parser.add_argument("--total-context-token-budget", type=int, default=3400)
    parser.add_argument("--max-comment-chars", type=int, default=900)
    parser.add_argument(
        "--allowed-outcome-types",
        type=str,
        default="BINARY,MULTIPLE_CHOICE",
    )
    parser.add_argument("--train-split-ratio", type=float, default=0.59)
    parser.add_argument("--val-split-ratio", type=float, default=0.26)
    parser.add_argument("--lambda-train-value", type=float, default=1.0)
    parser.add_argument(
        "--max-validation-examples",
        type=int,
        default=None,
        help="Optional cap on validation examples per user to speed up first GPU calls.",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> ValidateOnlyConfig:
    max_bets_per_user: Optional[int]
    if args.max_bets_per_user is None or int(args.max_bets_per_user) <= 0:
        max_bets_per_user = None
    else:
        max_bets_per_user = int(args.max_bets_per_user)
    user_ids = _parse_csv(str(args.user_ids))
    allowed_outcomes = tuple(value.upper() for value in _parse_csv(str(args.allowed_outcome_types)))
    if not allowed_outcomes:
        raise RuntimeError("--allowed-outcome-types must contain at least one value.")
    return ValidateOnlyConfig(
        strong_user_limit=int(args.user_limit),
        user_ids=user_ids,
        max_bets_per_user=max_bets_per_user,
        top_k_contexts=int(args.top_k_contexts),
        total_context_token_budget=int(args.total_context_token_budget),
        max_comment_chars=int(args.max_comment_chars),
        allowed_outcome_types=allowed_outcomes,
        train_split_ratio=float(args.train_split_ratio),
        val_split_ratio=float(args.val_split_ratio),
        worker_count=int(args.worker_count),
        lambda_grid=_parse_lambda_grid(str(args.lambda_grid)),
        deterministic_validation=bool(args.deterministic_validation),
        lambda_train_value=float(args.lambda_train_value),
        val_batch_size=int(args.val_batch_size),
        max_validation_examples=(
            int(args.max_validation_examples)
            if args.max_validation_examples is not None and int(args.max_validation_examples) > 0
            else None
        ),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = _config_from_args(args)
    run_validate_only(config)


if __name__ == "__main__":  # pragma: no cover
    main()
