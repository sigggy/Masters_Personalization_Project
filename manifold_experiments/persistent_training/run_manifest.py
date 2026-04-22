from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, TYPE_CHECKING

from sqlalchemy.orm import Session

from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient

from .db_helpers import list_active_user_ids

if TYPE_CHECKING:
    from .experiment_core import PersistentTrainingConfig


def _utcnow_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def build_run_manifest(
    *,
    session: Session,
    client: GPUWorkerClient,
    config: PersistentTrainingConfig,
    run_id: str,
) -> Dict[str, Any]:
    user_ids = list_active_user_ids(session, limit=config.strong_user_limit)
    worker_config: Dict[str, Any]
    try:
        worker_config = client.get_worker_config()
    except Exception as exc:
        worker_config = {"error": str(exc)}

    runner_commit = _git_commit_hash()
    model_name = worker_config.get("LORA_MODEL_NAME")
    return {
        "run_id": run_id,
        "created_at": _utcnow_iso(),
        "base_model": {
            "name": model_name,
            "revision": worker_config.get(
                "LORA_MODEL_REVISION", "TODO(server): expose model revision"
            ),
            "hash": worker_config.get("LORA_MODEL_HASH", "TODO(server): expose model hash"),
        },
        "lora_config": {
            "rank": worker_config.get("LORA_R"),
            "alpha": worker_config.get("LORA_ALPHA"),
            "dropout": worker_config.get("LORA_DROPOUT"),
            "target_modules": worker_config.get("LORA_TARGET_MODULES"),
        },
        "optimizer_config": {
            "learning_rate": worker_config.get("LORA_LR"),
            "weight_decay": "TODO(server): expose optimizer weight decay",
            "batch": "per-example train_step",
            "grad_accum": "TODO(client): add accumulation if needed",
            "max_steps_per_bet": 1,
        },
        "validation_config": {
            "batch_size": config.val_batch_size,
            "deterministic": config.deterministic_validation,
        },
        "lambda_grid": list(config.lambda_grid),
        "lambda_policy": {
            "lambda_train": config.lambda_train_value,
            "lambda_applied_at": [
                "adapter init/load",
                "validation sweep",
                "bake_scale_between_epochs",
                "worker cleanup",
            ],
            "weights_saved_are_baked_adapter": True,
            "evaluation_lambda": 1.0,
        },
        "split_policy": {
            "train_ratio": config.train_split_ratio,
            "val_ratio": config.val_split_ratio,
            "test_ratio": max(0.0, 1.0 - config.train_split_ratio - config.val_split_ratio),
            "split_freeze_policy": "if users/<user_id>/splits.json exists, reuse exactly; do not regenerate",
        },
        "best_checkpoint_semantics": {
            "description": "best checkpoint already includes baked scaling and must be evaluated at lambda=1.0",
            "enforce_best_lambda_on_eval": False,
        },
        "code_version": {
            "runner_git_commit": runner_commit,
            "worker_git_commit": worker_config.get(
                "WORKER_GIT_COMMIT", "TODO(server): expose worker git hash"
            ),
        },
        "users_included": user_ids,
        "config": config.to_manifest(),
    }


def _git_commit_hash() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return "unknown"
    return proc.stdout.strip() or "unknown"


__all__ = ["build_run_manifest"]
