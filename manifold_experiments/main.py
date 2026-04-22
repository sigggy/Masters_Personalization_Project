"""Minimal CLI entry point for running experiments."""

from __future__ import annotations

import argparse
from typing import Callable, Dict, Sequence

from dotenv import load_dotenv

from manifold_experiments.rag import main as rag_main
from manifold_experiments.agent_experiment import main as agent_experiment_main
from manifold_experiments.main_experiment import main as main_experiment_main
from manifold_experiments.adapter_params import main as adapter_params_main
from manifold_experiments.persistent_training import main as persistent_training_main
from manifold_experiments.persistent_experiment import main as persistent_experiment_main


ExperimentRunner = Callable[[str], None]
EXPERIMENT_RUNNERS: Dict[str, ExperimentRunner] = {
    "rag": lambda log_dir: rag_main.run(log_dir=log_dir),
    "main_experiment": lambda log_dir: main_experiment_main.run(log_dir=log_dir),
    "agent_experiment": lambda log_dir: agent_experiment_main.run(log_dir=log_dir),
    "adapter-params": lambda log_dir: adapter_params_main.run(log_dir=log_dir),
    "persistent-training": lambda log_dir: persistent_training_main.run(log_dir=log_dir),
    "persistent_experiment": lambda log_dir: persistent_experiment_main.run(log_dir=log_dir),
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run personalization experiments.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=sorted(EXPERIMENT_RUNNERS.keys()),
        help="Which experiment pipeline to execute.",
    )
    parser.add_argument(
        "--log-dir",
        required=True,
        help="Directory where run artifacts should be stored.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    runner = EXPERIMENT_RUNNERS.get(args.mode)
    if runner is None:
        parser.error(f"Unsupported mode '{args.mode}'.")

    load_dotenv()
    runner(args.log_dir)


if __name__ == "__main__":  # pragma: no cover
    main()
