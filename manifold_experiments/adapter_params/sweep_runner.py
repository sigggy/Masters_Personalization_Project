from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass, field, replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from sqlalchemy.orm import Session

from manifold_experiments.common.experiment_logger import ExperimentLogger
from manifold_experiments.main_experiment.experiment_helpers import fetch_strong_users
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient

from .experiment_core import Experiment, ExperimentConfig
from .experiment_helpers import utcnow_date, utcnow_iso

logger = logging.getLogger(__name__)


@dataclass
class SweepConfig:
    """Configuration for the adapter-params sweep."""

    strong_user_limit: int = 500
    cohort_size: int = 20
    train_split_ratio: float = 0.75
    run_name: Optional[str] = "adapter-params-long-sweep-4"
    notes: Optional[str] = ""
    max_steps: Optional[int] = 10
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "strong_user_limit": self.strong_user_limit,
            "cohort_size": self.cohort_size,
            "train_split_ratio": self.train_split_ratio,
            "run_name": self.run_name,
            "notes": self.notes,
            "max_steps": self.max_steps,
            "experiment": self.experiment.to_manifest(),
        }


def get_next_params(step_index: int) -> Optional[Dict[str, Any]]:
    """Deterministic sampler for LoRA hyperparameters."""

    if step_index < 0:
        return None

    base_seed = int(os.environ.get("SWEEP_SEED", "1337"))
    rng = random.Random(base_seed + step_index)

    r = rng.choices(
        population=[2, 4, 8, 16, 32, 64, 128],
        weights=[1, 2, 3, 6, 6, 3, 1],
        k=1,
    )[0]

    alpha_ratio = rng.choice([0.5, 1, 2, 4, 8])
    lora_alpha = max(1, int(round(r * alpha_ratio)))

    lora_dropout = rng.choice([0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30])

    target_sets = [
        "q_proj,v_proj",
        "q_proj,k_proj,v_proj,o_proj",
        "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    ]
    lora_target_modules = rng.choice(target_sets)

    return {
        "lora_r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_target_modules": lora_target_modules,
    }


def reset_workers_for_params(
    params: Mapping[str, Any],
    *,
    clients: Sequence[GPUWorkerClient],
) -> None:
    """Reload all worker processes with the provided LoRA parameters."""

    payload = dict(params)
    if not clients:
        return
    with ThreadPoolExecutor(max_workers=len(clients)) as executor:
        list(executor.map(lambda client: client.reload_adapter(payload), clients))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(payload, sort_keys=True))
        sink.write(os.linesep)


def _build_cohort_payload(
    config: SweepConfig,
    user_ids: Sequence[str],
) -> Dict[str, Any]:
    return {
        "created_at": utcnow_iso(),
        "created_on": utcnow_date(),
        "cohort_size": len(user_ids),
        "strong_user_limit": config.strong_user_limit,
        "ordering": ["bet_count DESC", "comment_count DESC", "user_id ASC"],
        "user_ids": list(user_ids),
    }


def _build_step_manifest(
    *,
    config: SweepConfig,
    params: Mapping[str, Any],
    step_index: int,
    user_ids: Sequence[str],
) -> Dict[str, Any]:
    step_config = replace(
        config.experiment,
        user_ids=tuple(user_ids),
        lora_params=dict(params),
        train_split_ratio=config.train_split_ratio,
        run_name=f"step-{step_index:04d}",
    )
    return {
        "created_at": utcnow_iso(),
        "created_on": utcnow_date(),
        "step_index": step_index,
        "params": dict(params),
        "cohort_user_ids": list(user_ids),
        "config": step_config.to_manifest(),
    }


def run_sweep(
    *,
    session: Session,
    session_factory,
    config: SweepConfig,
    clients: Sequence[GPUWorkerClient],
    run_logger: ExperimentLogger,
) -> None:
    run_dir = run_logger.run_dir
    steps_dir = run_dir / "steps"
    steps_dir.mkdir(exist_ok=True)

    strong_users = fetch_strong_users(session, config.strong_user_limit)
    cohort = strong_users[: config.cohort_size]
    user_ids = [user.user_id for user in cohort]

    _write_json(run_dir / "cohort.json", _build_cohort_payload(config, user_ids))

    summary_path = run_dir / "summary.jsonl"
    step_index = 0

    while True:
        if config.max_steps is not None and step_index >= config.max_steps:
            logger.info("Reached max_steps=%s; stopping sweep.", config.max_steps)
            break

        params = get_next_params(step_index)
        if params is None:
            logger.info("get_next_params returned no config for step %s; stopping sweep.", step_index)
            break

        step_index += 1
        step_name = f"step-{step_index:04d}"

        reset_workers_for_params(params, clients=clients)

        step_logger = ExperimentLogger(
            base_dir=str(steps_dir),
            run_name=step_name,
            manifest=_build_step_manifest(
                config=config,
                params=params,
                step_index=step_index,
                user_ids=user_ids,
            ),
            user_details_enabled=config.experiment.detailed_logging,
        )

        step_config = replace(
            config.experiment,
            user_ids=tuple(user_ids),
            lora_params=dict(params),
            train_split_ratio=config.train_split_ratio,
            run_name=step_name,
        )
        experiment = Experiment(
            session,
            session_factory,
            step_config,
            logger=step_logger,
            clients=clients,
        )
        metrics = experiment.run()

        summary_row = {
            "completed_at": utcnow_iso(),
            "step_index": step_index,
            "step_name": step_name,
            "params": dict(params),
            "llm_lora_eval_score": metrics.get("llm_lora_eval_score"),
            "llm_lora_train_score": metrics.get("llm_lora_train_score"),
            "random_baseline_accuracy": metrics.get("methods", {}).get("random_baseline", {}).get("accuracy"),
            "step_log_dir": str((steps_dir / step_name).relative_to(run_dir)),
        }
        _append_jsonl(summary_path, summary_row)


__all__ = ["SweepConfig", "run_sweep", "get_next_params"]
