"""Entry helpers for running persistent_experiment."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from dotenv import load_dotenv
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from manifold_experiments.agent import AgentToolClient
from manifold_experiments.common.context import create_session
from manifold_experiments.common.experiment_logger import ExperimentLogger
from manifold_experiments.main_experiment.experiment_helpers import utcnow_date, utcnow_iso
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient

from .artifact_reader import ArtifactDiscoveryResult, PersistentArtifactReader
from .experiment_core import Experiment, PersistentExperimentConfig


def _configure_stdout_logging(*, detailed_logging: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if detailed_logging else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
        force=True,
    )


def _require_env(key: str) -> str:
    value = os.getenv(key)
    if value is None or value == "":
        raise RuntimeError(
            f"{key} must be set in your .env before running persistent_experiment."
        )
    return value


def _parse_int_env_with_default(key: str, *, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return int(default)
    try:
        return int(raw.strip())
    except (TypeError, ValueError):
        raise RuntimeError(f"{key} must be an integer.")


def _parse_csv_env(key: str) -> Optional[Tuple[str, ...]]:
    raw = os.getenv(key)
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        return None
    return tuple(items)


def _parse_worker_hosts() -> list[str]:
    hosts_raw = os.getenv("GPU_WORKER_HOSTS")
    if hosts_raw:
        hosts = [host.strip() for host in hosts_raw.split(",") if host.strip()]
        if not hosts:
            raise RuntimeError("GPU_WORKER_HOSTS must contain at least one host.")
        return hosts
    return [_require_env("GPU_WORKER_HOST")]


def _build_worker_clients(*, request_logging_enabled: bool) -> list[GPUWorkerClient]:
    hosts = _parse_worker_hosts()
    base_port_raw = _require_env("GPU_WORKER_BASE_PORT")
    worker_count_raw = _require_env("GPU_WORKER_COUNT")

    try:
        base_port = int(base_port_raw)
    except (TypeError, ValueError):
        raise RuntimeError("GPU_WORKER_BASE_PORT must be an integer.")
    try:
        worker_count = int(worker_count_raw)
    except (TypeError, ValueError):
        raise RuntimeError("GPU_WORKER_COUNT must be an integer.")
    if worker_count <= 0:
        raise RuntimeError("GPU_WORKER_COUNT must be greater than zero.")

    clients: list[GPUWorkerClient] = []
    for host in hosts:
        for idx in range(worker_count):
            clients.append(
                GPUWorkerClient(
                    f"http://{host}:{base_port + idx}",
                    request_logging_enabled=request_logging_enabled,
                )
            )
    return clients


def _build_gpu_manifest(clients: Sequence[GPUWorkerClient]) -> dict:
    try:
        first = clients[0]
        return {
            "gpu_worker_base_url": first.worker_url,
            "gpu_worker_base_urls": [entry.worker_url for entry in clients],
            "gpu_worker_config": first.get_worker_config(),
        }
    except Exception as exc:  # pragma: no cover - manifest should still be written
        return {
            "gpu_worker_base_url": None,
            "gpu_worker_config_error": str(exc),
        }


def _build_config() -> PersistentExperimentConfig:
    raw_allowed_outcomes = _parse_csv_env("PERSISTENT_EXPERIMENT_ALLOWED_OUTCOME_TYPES")
    allowed_outcomes = (
        tuple(value.upper() for value in raw_allowed_outcomes)
        if raw_allowed_outcomes
        else ("BINARY", "MULTIPLE_CHOICE")
    )
    run_name = os.getenv("PERSISTENT_EXPERIMENT_RUN_NAME", "persistent-experiment").strip()
    if not run_name:
        raise RuntimeError("PERSISTENT_EXPERIMENT_RUN_NAME must be a non-empty string.")

    config_payload: Dict[str, Any] = {
        "training_run_dir": _require_env("PERSISTENT_TRAINING_RUN_DIR"),
        "allowed_outcome_types": allowed_outcomes,
        "run_name": run_name,
        "notes": os.getenv(
            "PERSISTENT_EXPERIMENT_NOTES",
            "evaluate frozen persistent-training test splits",
        ),
        "agent_tool_api_base_url": os.getenv(
            "AGENT_TOOL_API_BASE_URL", "http://127.0.0.1:8090"
        ),
        "agent_tool_api_timeout_s": _parse_int_env_with_default(
            "AGENT_TOOL_API_TIMEOUT_S",
            default=30,
        ),
        "top_k_contexts": _parse_int_env_with_default(
            "PERSISTENT_EXPERIMENT_TOP_K_CONTEXTS",
            default=5,
        ),
        "total_context_token_budget": _parse_int_env_with_default(
            "PERSISTENT_EXPERIMENT_TOTAL_CONTEXT_TOKEN_BUDGET",
            default=3400,
        ),
        "max_comment_chars": _parse_int_env_with_default(
            "PERSISTENT_EXPERIMENT_MAX_COMMENT_CHARS",
            default=900,
        ),
    }

    try:
        return PersistentExperimentConfig.model_validate(config_payload)
    except ValidationError as exc:
        raise RuntimeError(f"Invalid persistent_experiment config: {exc}") from exc


def _build_training_manifest_digest(run_manifest: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "run_id": run_manifest.get("run_id"),
        "created_at": run_manifest.get("created_at"),
        "base_model": run_manifest.get("base_model"),
        "lora_config": run_manifest.get("lora_config"),
        "split_policy": run_manifest.get("split_policy"),
        "lambda_policy": run_manifest.get("lambda_policy"),
        "best_checkpoint_semantics": run_manifest.get("best_checkpoint_semantics"),
    }


def _build_manifest(
    *,
    config: PersistentExperimentConfig,
    discovery: ArtifactDiscoveryResult,
    clients: Sequence[GPUWorkerClient],
) -> Dict[str, Any]:
    manifest = {
        "created_at": utcnow_iso(),
        "created_on": utcnow_date(),
        "config": config.to_manifest(),
        "training_run_dir": config.training_run_dir,
        "training_run_manifest_digest": _build_training_manifest_digest(
            discovery.run_manifest
        ),
        "checkpoint_selection": {
            "checkpoint_source": "best",
            "fallback_enabled": False,
            "evaluation_lambda": 1.0,
        },
        "adapter_prompt_mode": "rag",
        "discovery": {
            "selected_user_count": len(discovery.user_specs),
            "invalid_user_count": len(discovery.invalid_user_reasons),
            "invalid_users": dict(discovery.invalid_user_reasons),
            "training_run_total_seconds": discovery.training_run_total_seconds,
            "selected_users_training_total_seconds": sum(
                float(spec.training_time_seconds) for spec in discovery.user_specs
            ),
        },
        "gpu_worker": _build_gpu_manifest(clients),
    }
    if config.notes:
        manifest["notes"] = config.notes
    return manifest


def run(*, log_dir: str) -> None:
    load_dotenv()
    postgres_uri = os.environ.get("POSTGRES_URI")
    if not postgres_uri:
        raise RuntimeError("POSTGRES_URI must be set before running persistent_experiment.")

    config = _build_config()
    _configure_stdout_logging(detailed_logging=config.detailed_logging)
    clients = _build_worker_clients(request_logging_enabled=config.detailed_logging)
    reader = PersistentArtifactReader(config.training_run_dir)
    discovery = reader.discover_user_specs(
        user_ids=config.user_ids,
        strong_user_limit=config.strong_user_limit,
        max_bets_per_user=config.max_bets_per_user,
    )

    root_session = create_session(postgres_uri)
    session_factory = sessionmaker(
        bind=root_session.get_bind(),
        expire_on_commit=False,
        class_=Session,
    )
    logger = ExperimentLogger(
        base_dir=log_dir,
        run_name=config.run_name,
        manifest=_build_manifest(config=config, discovery=discovery, clients=clients),
        user_details_enabled=config.detailed_logging,
    )
    if config.detailed_logging:
        GPUWorkerClient.configure_file_logging(str(logger.run_dir / "client_requests.log"))
        AgentToolClient.configure_file_logging(str(logger.run_dir / "agent_tool_requests.log"))

    try:
        experiment = Experiment(
            session_factory=session_factory,
            config=config,
            logger=logger,
            clients=clients,
            user_specs=discovery.user_specs,
            invalid_user_reasons=discovery.invalid_user_reasons,
        )
        experiment.run()
    finally:
        root_session.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(
        "Use the CLI: python -m manifold_experiments --mode persistent_experiment --log-dir <path>"
    )
