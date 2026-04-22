"""Entry helpers for running the adapter-params sweep."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from sqlalchemy.orm import Session, sessionmaker

from manifold_experiments.common.context import create_session
from manifold_experiments.common.experiment_logger import ExperimentLogger
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient

from .experiment_helpers import utcnow_date, utcnow_iso
from .sweep_runner import SweepConfig, run_sweep

CONFIG = SweepConfig()


def _require_env(key: str) -> str:
    value = os.getenv(key)
    if value is None or value == "":
        raise RuntimeError(f"{key} must be set in your .env before running the experiment.")
    return value


def _parse_worker_hosts() -> list[str]:
    hosts_raw = os.getenv("GPU_WORKER_HOSTS")
    if hosts_raw:
        hosts = [host.strip() for host in hosts_raw.split(",") if host.strip()]
        if not hosts:
            raise RuntimeError("GPU_WORKER_HOSTS must contain at least one host.")
        return hosts
    return [_require_env("GPU_WORKER_HOST")]


def _build_worker_clients() -> list[GPUWorkerClient]:
    hosts = _parse_worker_hosts()
    base_port_raw = _require_env("GPU_WORKER_BASE_PORT")
    num_workers_raw = _require_env("GPU_WORKER_COUNT")

    try:
        base_port_int = int(base_port_raw)
    except (TypeError, ValueError):
        raise RuntimeError("GPU_WORKER_BASE_PORT must be an integer.")

    try:
        num_workers_int = int(num_workers_raw)
    except (TypeError, ValueError):
        raise RuntimeError("GPU_WORKER_COUNT must be an integer.")

    if num_workers_int <= 0:
        raise RuntimeError("GPU_WORKER_COUNT must be greater than zero.")

    clients: list[GPUWorkerClient] = []
    for host in hosts:
        for i in range(num_workers_int):
            clients.append(GPUWorkerClient(f"http://{host}:{base_port_int + i}"))
    return clients


def _build_gpu_manifest() -> dict:
    try:
        clients = _build_worker_clients()
        client = clients[0]
        return {
            "gpu_worker_base_url": client.worker_url,
            "gpu_worker_base_urls": [entry.worker_url for entry in clients],
            "gpu_worker_config": client.get_worker_config(),
        }
    except Exception as exc:  # pragma: no cover - manifest should still be written
        return {
            "gpu_worker_base_url": None,
            "gpu_worker_config_error": str(exc),
        }


def _build_manifest(config: SweepConfig) -> dict:
    manifest = {
        "created_at": utcnow_iso(),
        "created_on": utcnow_date(),
        "config": config.to_manifest(),
        "gpu_worker": _build_gpu_manifest(),
    }
    if config.notes:
        manifest["notes"] = config.notes
    return manifest


def run(*, log_dir: str) -> None:
    load_dotenv()
    postgres_uri = os.environ.get("POSTGRES_URI")
    if not postgres_uri:
        raise RuntimeError("POSTGRES_URI must be set before running the experiment.")

    clients = _build_worker_clients()
    session = create_session(postgres_uri)
    session_factory = sessionmaker(bind=session.get_bind(), expire_on_commit=False, class_=Session)
    sweep_logger = ExperimentLogger(
        base_dir=log_dir,
        run_name=CONFIG.run_name,
        manifest=_build_manifest(CONFIG),
        user_details_enabled=CONFIG.experiment.detailed_logging,
    )
    if CONFIG.experiment.detailed_logging:
        GPUWorkerClient.configure_file_logging(
            str(sweep_logger.run_dir / "client_requests.log")
        )

    try:
        run_sweep(
            session=session,
            session_factory=session_factory,
            config=CONFIG,
            clients=clients,
            run_logger=sweep_logger,
        )
    finally:
        session.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit("Use the CLI: python -m manifold_experiments --mode adapter-params --log-dir <path>")
