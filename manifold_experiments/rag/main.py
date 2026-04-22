"""Entry helpers for running the RAG experiment."""

from __future__ import annotations

import os
from dotenv import load_dotenv
from manifold_experiments.common.llm import LLMConfig
from manifold_experiments.common.runner import run_experiment
from .experiment_core import Experiment, ExperimentConfig

CONFIG = ExperimentConfig()


def _build_experiment(session, session_factory, config, llm, logger):
    return Experiment(
        session,
        session_factory,
        config,
        llm=llm,
        logger=logger,
    )


def run(*, log_dir: str) -> None:
    load_dotenv()
    postgres_uri = os.environ.get("POSTGRES_URI")
    if not postgres_uri:
        raise RuntimeError("POSTGRES_URI must be set before running the experiment.")

    run_experiment(
        postgres_uri=postgres_uri,
        config=CONFIG,
        build_experiment=_build_experiment,
        llm_config=LLMConfig.from_env(),
        log_dir=log_dir,
        manifest_extra=None,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit("Use the CLI: python -m manifold_experiments --mode rag --log-dir <path>")
