"""Entry helpers for running the agent-only experiment."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from sqlalchemy.orm import Session, sessionmaker

from manifold_experiments.common.context import create_session
from manifold_experiments.common.experiment_logger import ExperimentLogger
from manifold_experiments.main_experiment.experiment_helpers import utcnow_date, utcnow_iso
from manifold_experiments.agent import AgentToolClient
from .experiment_core import Experiment, ExperimentConfig

CONFIG = ExperimentConfig()


def _build_manifest(config: ExperimentConfig) -> dict:
    manifest = {
        "created_at": utcnow_iso(),
        "created_on": utcnow_date(),
        "config": config.to_manifest(),
    }
    if config.notes:
        manifest["notes"] = config.notes
    return manifest


def run(*, log_dir: str) -> None:
    load_dotenv()
    postgres_uri = os.environ.get("POSTGRES_URI")
    if not postgres_uri:
        raise RuntimeError("POSTGRES_URI must be set before running the experiment.")

    session = create_session(postgres_uri)
    session_factory = sessionmaker(bind=session.get_bind(), expire_on_commit=False, class_=Session)
    logger = ExperimentLogger(
        base_dir=log_dir,
        run_name=CONFIG.run_name,
        manifest=_build_manifest(CONFIG),
        user_details_enabled=CONFIG.detailed_logging,
    )
    if CONFIG.detailed_logging:
        AgentToolClient.configure_file_logging(
            str(logger.run_dir / "agent_tool_requests.log")
        )

    try:
        experiment = Experiment(
            session,
            session_factory,
            CONFIG,
            logger=logger,
        )
        experiment.run()
    finally:
        session.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit("Use the CLI: python -m manifold_experiments --mode agent_experiment --log-dir <path>")
