"""Orchestration layer for running experiments end-to-end."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable, Dict, Mapping, Optional

from .experiment_logger import ExperimentLogger
from .llm import LLM, LLMConfig


BuildExperiment = Callable[[Any, Any, Any, LLM, ExperimentLogger], Any]


def _llm_manifest(config: LLMConfig) -> Dict[str, Any]:
    manifest = asdict(config)
    manifest.pop("api_key", None)
    return manifest


def _utcnow_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _utcnow_date() -> str:
    return datetime.now(tz=timezone.utc).strftime("%d-%m-%Y")


def run_experiment(
    *,
    postgres_uri: str,
    config: Any,
    build_experiment: BuildExperiment,
    llm_config: Optional[LLMConfig] = None,
    log_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    manifest_extra: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Execute the experiment with the provided configuration and dependencies."""

    if not log_dir:
        raise ValueError("log_dir is required and must be provided by the caller.")

    llm_cfg = llm_config or LLMConfig.from_env()
    llm = LLM(llm_cfg)
    from sqlalchemy.orm import Session, sessionmaker
    from .context import create_session

    base_dir = log_dir
    name = run_name or config.run_name
    manifest: Dict[str, Any] = {
        "created_at": _utcnow_iso(),
        "created_on": _utcnow_date(),
        "config": config.to_manifest(),
        "llm": _llm_manifest(llm_cfg),
    }
    if config.notes:
        manifest["notes"] = config.notes
    if manifest_extra:
        manifest["extras"] = dict(manifest_extra)

    logger = ExperimentLogger(
        base_dir=base_dir,
        run_name=name,
        manifest=manifest,
        user_details_enabled=getattr(
            config,
            "detailed_logging",
            getattr(config, "log_user_details", True),
        ),
    )

    session = create_session(postgres_uri)
    session_factory = sessionmaker(bind=session.get_bind(), expire_on_commit=False, class_=Session)
    try:
        experiment = build_experiment(
            session,
            session_factory,
            config,
            llm,
            logger,
        )
        run = getattr(experiment, "run", None)
        if not callable(run):
            raise RuntimeError("Experiment implementations must provide a callable 'run' method.")
        return run()
    finally:
        session.close()


def rag_experiment(func: Callable[..., Mapping[str, Any]]):
    """Decorator for lightweight experiment entry points."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        settings = func(*args, **kwargs)
        if not isinstance(settings, Mapping):
            raise ValueError("rag_experiment functions must return a mapping of settings.")

        postgres_uri = settings.get("postgres_uri")
        config = settings.get("config")
        build_experiment = settings.get("build_experiment")
        if not isinstance(postgres_uri, str) or not postgres_uri.strip():
            raise ValueError("postgres_uri is required and must be a non-empty string.")
        if config is None:
            raise ValueError("config must be provided.")
        if not callable(build_experiment):
            raise ValueError("build_experiment must be provided and callable.")

        return run_experiment(
            postgres_uri=postgres_uri,
            config=config,
            build_experiment=build_experiment,
            llm_config=settings.get("llm_config"),
            log_dir=settings.get("log_dir"),
            run_name=settings.get("run_name"),
            manifest_extra=settings.get("manifest_extra"),
        )

    return wrapper


# Backward compatibility for legacy misspelling.
rag_expierment = rag_experiment


__all__ = ["run_experiment", "rag_experiment", "rag_expierment"]
