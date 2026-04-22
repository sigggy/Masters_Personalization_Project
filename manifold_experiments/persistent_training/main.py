"""Entry helpers for running persistent per-user LoRA training."""

from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv
from sqlalchemy.orm import Session, sessionmaker

from manifold_experiments.common.context import create_session
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient

from .artifact_store import PersistentArtifactStore
from .experiment_core import (
    PersistentTrainingConfig,
    PersistentTrainingRunner,
)
from .run_manifest import build_run_manifest
from .tensorboard_logger import PersistentTensorboardLogger


def _configure_stdout_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
        force=True,
    )


def _require_env(key: str) -> str:
    value = os.getenv(key)
    if value is None or value == "":
        raise RuntimeError(f"{key} must be set in your .env before running persistent training.")
    return value


def _resolve_worker_host() -> str:
    hosts_raw = os.getenv("GPU_WORKER_HOSTS")
    if hosts_raw:
        hosts = [host.strip() for host in hosts_raw.split(",") if host.strip()]
        if not hosts:
            raise RuntimeError("GPU_WORKER_HOSTS must contain at least one host.")
        return hosts[0]
    return _require_env("GPU_WORKER_HOST")


def _build_config() -> PersistentTrainingConfig:
    config = PersistentTrainingConfig()
    run_name = (config.run_name or "").strip()
    if not run_name:
        raise RuntimeError(
            "PersistentTrainingConfig.run_name must be a non-empty string."
        )
    config.run_name = run_name
    return config


def _build_worker_clients(config: PersistentTrainingConfig) -> list[GPUWorkerClient]:
    host = _resolve_worker_host()
    base_port_raw = _require_env("GPU_WORKER_BASE_PORT")
    try:
        base_port = int(base_port_raw)
    except (TypeError, ValueError):
        raise RuntimeError("GPU_WORKER_BASE_PORT must be an integer.")
    clients = [
        GPUWorkerClient(
            f"http://{host}:{base_port + i}",
            request_logging_enabled=False,
        )
        for i in range(config.worker_count)
    ]
    return clients


def run(*, log_dir: str) -> None:
    _configure_stdout_logging()
    load_dotenv()
    postgres_uri = os.environ.get("POSTGRES_URI")
    if not postgres_uri:
        raise RuntimeError("POSTGRES_URI must be set before running persistent training.")

    config = _build_config()
    clients = _build_worker_clients(config)
    root_session = create_session(postgres_uri)
    artifacts: PersistentArtifactStore | None = None
    tensorboard_logger: PersistentTensorboardLogger | None = None
    lock_acquired = False
    try:
        session_factory = sessionmaker(
            bind=root_session.get_bind(),
            expire_on_commit=False,
            class_=Session,
        )
        artifacts = PersistentArtifactStore(base_dir=log_dir, run_name=config.run_name)
        tensorboard_logger = PersistentTensorboardLogger(
            log_dir=artifacts.run_dir / config.tensorboard_log_subdir,
            enabled=config.tensorboard_enabled,
            flush_secs=config.tensorboard_flush_secs,
        )

        artifacts.acquire_run_lock()
        lock_acquired = True
        manifest = build_run_manifest(
            session=root_session,
            client=clients[0],
            config=config,
            run_id=artifacts.run_id,
        )
        artifacts.write_run_manifest(manifest)

        runner = PersistentTrainingRunner(
            session_factory=session_factory,
            clients=clients,
            config=config,
            artifacts=artifacts,
            tensorboard_logger=tensorboard_logger,
        )
        runner.run()
    finally:
        if tensorboard_logger is not None:
            tensorboard_logger.close()
        if lock_acquired and artifacts is not None:
            artifacts.release_run_lock()
        root_session.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(
        "Use the CLI: python -m manifold_experiments --mode persistent-training --log-dir <path>"
    )
