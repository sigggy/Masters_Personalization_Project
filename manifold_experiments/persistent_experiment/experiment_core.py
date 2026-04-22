from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from manifold_common.models import StrongUser as StrongUserModel
from manifold_common.models.context_m import LLMAnswer, UserGroundTruth
from manifold_experiments.agent import (
    AgentConfig,
    AgentToolClient,
    CompactorConfig,
    GeminiAgentClient,
    UserContextCompactor,
)
from manifold_experiments.agent.agent_runner import AgentRequest, AgentRunner
from manifold_experiments.agent.prompt import AgentPrompt, BuildAgentPromptRequest
from manifold_experiments.common.context import (
    ContextLookupError,
    build_rag_user_context,
    get_bet_context,
    get_contract_context,
    get_user_context,
    get_user_ground_truth,
)
from manifold_experiments.common.experiment_logger import ExperimentLogger
from manifold_experiments.common.ground_truth import RandomGroundTruth, RandomGroundTruthStats
from manifold_experiments.common.llm import GeminiOutcomeClient
from manifold_experiments.common.loss import exact_match_accuracy
from manifold_experiments.common.user_commit_policy import (
    UserCommitDecision,
    validate_min_successful_round_fraction,
)
from manifold_experiments.common.metrics_breakdown import (
    build_method_accuracy_summary as _build_method_accuracy_summary,
    build_per_user_scores as _build_per_user_scores,
)
from manifold_experiments.main_experiment.experiment_helpers import (
    RoundTask,
    compute_random_ground_truth,
    is_supported_contract,
    safe_float,
    utcnow_iso,
)
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient
from manifold_experiments.main_experiment.worker_coordinator import WorkerCoordinator
from manifold_experiments.main_experiment.prompt import Prompt

from .artifact_reader import UserEvaluationSpec
from .resource_metrics import (
    ExperimentResourceMetrics,
    build_methods_with_resources as _build_methods_with_resource_metrics,
)
from .token_usage import (
    aggregate_agent_trace_token_usage as _aggregate_agent_trace_token_usage,
    normalize_token_usage as _normalize_token_usage,
)


class PersistentExperimentConfig(BaseModel):
    """Single source of truth for persistent_experiment runtime settings."""

    model_config = ConfigDict(frozen=True)

    training_run_dir: str
    user_ids: Optional[Tuple[str, ...]] = None
    strong_user_limit: Optional[int] = None
    max_bets_per_user: Optional[int] = None

    top_k_contexts: int = 5
    total_context_token_budget: int = 3400
    max_comment_chars: int = 900
    allowed_outcome_types: Tuple[str, ...] = ("BINARY", "MULTIPLE_CHOICE")
    run_name: Optional[str] = "persistent-experiment-v2-test"
    notes: Optional[str] = "evaluate frozen persistent-training test splits"
    detailed_logging: bool = False
    deterministic_adapter: bool = True
    min_successful_round_fraction_for_commit: float = Field(default=0.5, ge=0.0, le=1.0)

    agent_config: AgentConfig = Field(default_factory=AgentConfig)
    agent_tool_api_base_url: str = "http://127.0.0.1:8090"
    agent_tool_api_timeout_s: int = 30
    compactor_config: CompactorConfig = Field(default_factory=CompactorConfig)

    def to_manifest(self) -> Dict[str, Any]:
        payload = self.model_dump()
        payload["allowed_outcome_types"] = list(self.allowed_outcome_types)
        if self.user_ids is not None:
            payload["user_ids"] = list(self.user_ids)
        payload["agent_config"] = self.agent_config.model_dump()
        payload["compactor_config"] = self.compactor_config.model_dump()
        return payload


@dataclass
class MethodResult:
    name: str
    answer: LLMAnswer
    attempts: int
    attempted_answers: List[str]
    score: float
    prompt: str
    parsed_invalid_choice: bool = False
    token_usage: Optional[Dict[str, Any]] = None
    timing_seconds: Optional[Dict[str, float]] = None


@dataclass
class AgentMethodResult:
    method: MethodResult
    trace: Mapping[str, Any]


@dataclass
class RoundThreadRuntime:
    agent_llm_client: GeminiAgentClient
    gemini_baseline: GeminiOutcomeClient
    agent_runner: AgentRunner


@dataclass(frozen=True)
class RoundInputs:
    task: RoundTask
    adapter_id: str
    lambda_value: float
    deterministic_adapter: bool
    allowed_outcomes: set[str]
    ground_truth: UserGroundTruth
    baseline_prompt: str
    adapter_prompt: str
    answer_choices: List[str]
    retrieved_contexts: Mapping[str, Any]
    agent_request: AgentRequest


def _clean_outcome_text(value: Any) -> str:
    text = str(value).strip()
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1]
    text = text.replace('\\"', "").replace("\\'", "")
    return text.strip()


def _canonical_choice(answer: str, answer_choices: Sequence[str]) -> Optional[str]:
    target = _clean_outcome_text(answer).upper()
    if not target:
        return None
    for choice in answer_choices:
        cleaned = _clean_outcome_text(choice)
        if cleaned and cleaned.upper() == target:
            return cleaned
    return None


def _sorted_choices(values: Sequence[str]) -> List[str]:
    return sorted([str(value) for value in values], key=lambda value: value.upper())


def _agent_final_answer_empty(trace: Mapping[str, Any]) -> bool:
    steps = trace.get("steps")
    if not isinstance(steps, list):
        return False

    for step in reversed(steps):
        if not isinstance(step, Mapping):
            continue
        if str(step.get("action", "")).lower() != "final":
            continue
        return bool(step.get("answer_empty", False))
    return False


def _coerce_nonnegative_seconds(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if parsed < 0:
        return 0.0
    return float(parsed)


def _agent_trace_timing_seconds(
    *,
    trace: Mapping[str, Any],
    total_seconds: float,
) -> Dict[str, float]:
    total = _coerce_nonnegative_seconds(total_seconds)
    tool_seconds = _coerce_nonnegative_seconds(trace.get("tool_cycle_elapsed_seconds_total"))
    if tool_seconds <= 0.0:
        step_total = 0.0
        steps = trace.get("steps")
        if isinstance(steps, list):
            for step in steps:
                if not isinstance(step, Mapping):
                    continue
                if str(step.get("action", "")).lower() != "tool_call":
                    continue
                step_tool_seconds = _coerce_nonnegative_seconds(step.get("tool_elapsed_seconds"))
                if step_tool_seconds <= 0.0:
                    continue
                step_cycle_seconds = _coerce_nonnegative_seconds(
                    step.get("tool_cycle_elapsed_seconds")
                )
                if step_cycle_seconds > 0.0:
                    step_total += step_cycle_seconds
                    continue
                step_llm_seconds = _coerce_nonnegative_seconds(step.get("llm_elapsed_seconds"))
                step_total += step_llm_seconds + step_tool_seconds
        if step_total > 0.0:
            tool_seconds = step_total
        else:
            tool_seconds = _coerce_nonnegative_seconds(trace.get("tool_elapsed_seconds_total"))

    return {
        "total": total,
        "tool_calls": min(total, tool_seconds),
    }


def _build_round_inputs(
    *,
    session: Session,
    task: RoundTask,
    adapter_id: str,
    lambda_value: float,
    config: PersistentExperimentConfig,
    allowed_outcomes: set[str],
    compacted_bets_memory: str,
    compacted_comments_memory: str,
) -> RoundInputs:
    ground_truth, _, _ = get_user_ground_truth(session, task.bet.id)

    baseline_builder = Prompt(
        session,
        max_comment_chars=config.max_comment_chars,
        context_token_budget=config.total_context_token_budget,
    )
    baseline_prompt = baseline_builder.build_without_context(
        user=task.user,
        contract=task.contract,
        before_time=task.bet.created_time,
    )
    baseline_choices = _sorted_choices(baseline_builder.answer_choices())
    if not baseline_choices:
        raise RuntimeError(
            f"No answer choices available for bet '{task.bet.id}' while building baseline prompt."
        )

    adapter_builder = Prompt(
        session,
        max_comment_chars=config.max_comment_chars,
        context_token_budget=config.total_context_token_budget,
    )
    adapter_prompt, _ = adapter_builder.build_with_context(
        user=task.user,
        contract=task.contract,
        before_time=task.bet.created_time,
        top_k=config.top_k_contexts,
        allowed_outcomes=allowed_outcomes,
        fallback_budget=None,
    )
    adapter_choices = _sorted_choices(adapter_builder.answer_choices())
    if not adapter_choices:
        raise RuntimeError(
            f"No answer choices available for bet '{task.bet.id}' while building adapter prompt."
        )

    if {value.upper() for value in baseline_choices} != {
        value.upper() for value in adapter_choices
    }:
        raise RuntimeError(
            f"Answer choice mismatch for bet '{task.bet.id}' between baseline and adapter prompt construction."
        )

    answer_choices = adapter_choices
    agent_prompt_builder = AgentPrompt(session)
    explore_prompt, final_prompt, agent_answer_choices = agent_prompt_builder.build_prompts(
        BuildAgentPromptRequest(
            user=task.user,
            contract=task.contract,
            answer_choices=answer_choices,
            compacted_bets_memory=compacted_bets_memory,
            compacted_comments_memory=compacted_comments_memory,
        )
    )
    agent_request = AgentRequest(
        prompt=explore_prompt,
        final_prompt=final_prompt,
        answer_choices=agent_answer_choices,
        as_of_time=task.bet.created_time,
        metadata={
            "user_id": task.user.id,
            "contract_id": task.contract.id,
            "bet_id": task.bet.id,
            "bet_created_time": task.bet.created_time.isoformat(),
        },
    )

    return RoundInputs(
        task=task,
        adapter_id=adapter_id,
        lambda_value=lambda_value,
        deterministic_adapter=config.deterministic_adapter,
        allowed_outcomes=allowed_outcomes,
        ground_truth=ground_truth,
        baseline_prompt=baseline_prompt,
        adapter_prompt=adapter_prompt,
        answer_choices=answer_choices,
        retrieved_contexts=adapter_builder.retrieved_contexts(),
        agent_request=agent_request,
    )


def run_adapter_method(
    *,
    client: GPUWorkerClient,
    inputs: RoundInputs,
    logger: logging.Logger,
) -> MethodResult:
    started_at = time.perf_counter()
    response = client.generate(
        prompt=inputs.adapter_prompt,
        answer_choices=list(inputs.answer_choices),
        adapter_id=inputs.adapter_id,
        use_adapter=True,
        deterministic=inputs.deterministic_adapter,
    )
    attempts = int(response.get("attempts", 0))
    attempted_answers = [str(item) for item in response.get("attempted_answers", [])]
    success = bool(response.get("success"))
    answer_text_raw = _clean_outcome_text(response.get("answer", ""))

    if not success:
        logger.error(
            "persistent_adapter parse failure for bet %s (user %s): success=false attempts=%s",
            inputs.task.bet.id,
            inputs.task.user.id,
            attempts,
        )
        raise RuntimeError(
            f"persistent_adapter parse failure for bet {inputs.task.bet.id}: no parseable answer."
        )
    if not answer_text_raw:
        answer_text = "UNKNOWN"
        parsed_invalid_choice = True
        logger.warning(
            "persistent_adapter returned empty answer for bet %s (user %s) despite success=true. Counting as incorrect invalid choice.",
            inputs.task.bet.id,
            inputs.task.user.id,
        )
    else:
        canonical = _canonical_choice(answer_text_raw, inputs.answer_choices)
        parsed_invalid_choice = canonical is None
        answer_text = canonical if canonical is not None else answer_text_raw
        if parsed_invalid_choice:
            logger.warning(
                "persistent_adapter returned answer outside allowed choices for bet %s (user %s): answer=%r choices=%s",
                inputs.task.bet.id,
                inputs.task.user.id,
                answer_text_raw,
                list(inputs.answer_choices),
            )

    answer = LLMAnswer(answer_text=answer_text)
    score = exact_match_accuracy(inputs.ground_truth, answer)
    token_usage = _normalize_token_usage(
        response.get("token_usage"),
        prompt=inputs.adapter_prompt,
        attempted_answers=attempted_answers,
        fallback_calls=max(1, attempts),
    )
    inference_seconds = max(0.0, time.perf_counter() - started_at)
    return MethodResult(
        name="persistent_adapter",
        answer=answer,
        attempts=attempts,
        attempted_answers=attempted_answers,
        score=score,
        prompt=inputs.adapter_prompt,
        parsed_invalid_choice=parsed_invalid_choice,
        token_usage=token_usage,
        timing_seconds={"total": inference_seconds},
    )


def run_gemini_baseline(
    *,
    client: GeminiOutcomeClient,
    inputs: RoundInputs,
    logger: logging.Logger,
) -> MethodResult:
    started_at = time.perf_counter()
    response = client.generate_outcome(inputs.baseline_prompt, inputs.answer_choices)
    attempts = int(response.get("attempts", 0))
    attempted_answers = [str(item) for item in response.get("attempted_answers", [])]
    success = bool(response.get("success"))
    answer_text_raw = _clean_outcome_text(response.get("answer", ""))

    if not success:
        logger.error(
            "gemini_baseline parse failure for bet %s (user %s): success=false attempts=%s",
            inputs.task.bet.id,
            inputs.task.user.id,
            attempts,
        )
        raise RuntimeError(
            f"gemini_baseline parse failure for bet {inputs.task.bet.id}: no parseable answer."
        )
    if not answer_text_raw:
        answer_text = "UNKNOWN"
        parsed_invalid_choice = True
        logger.warning(
            "gemini_baseline returned empty answer for bet %s (user %s) despite success=true. Counting as incorrect invalid choice.",
            inputs.task.bet.id,
            inputs.task.user.id,
        )
    else:
        canonical = _canonical_choice(answer_text_raw, inputs.answer_choices)
        parsed_invalid_choice = canonical is None
        answer_text = canonical if canonical is not None else answer_text_raw
        if parsed_invalid_choice:
            logger.warning(
                "gemini_baseline returned answer outside allowed choices for bet %s (user %s): answer=%r choices=%s",
                inputs.task.bet.id,
                inputs.task.user.id,
                answer_text_raw,
                list(inputs.answer_choices),
            )

    answer = LLMAnswer(answer_text=answer_text)
    score = exact_match_accuracy(inputs.ground_truth, answer)
    token_usage = _normalize_token_usage(
        response.get("token_usage"),
        prompt=inputs.baseline_prompt,
        attempted_answers=attempted_answers,
        fallback_calls=max(1, attempts),
    )
    inference_seconds = max(0.0, time.perf_counter() - started_at)
    return MethodResult(
        name="gemini_baseline",
        answer=answer,
        attempts=attempts,
        attempted_answers=attempted_answers,
        score=score,
        prompt=inputs.baseline_prompt,
        parsed_invalid_choice=parsed_invalid_choice,
        token_usage=token_usage,
        timing_seconds={"total": inference_seconds},
    )


def run_agent_method(
    *,
    runner: AgentRunner,
    inputs: RoundInputs,
    logger: logging.Logger,
) -> AgentMethodResult:
    started_at = time.perf_counter()
    result = runner.run(inputs.agent_request)
    answer_text_raw = _clean_outcome_text(result.answer)
    parsed_invalid_choice = False
    if not answer_text_raw or _agent_final_answer_empty(result.trace):
        stop_reason = None
        if isinstance(result.trace, Mapping):
            stop_reason = result.trace.get("stop_reason")
        answer_text = "UNKNOWN"
        parsed_invalid_choice = True
        logger.warning(
            "llm_agent empty final answer for bet %s (user %s): answer=%r stop_reason=%r. Counting as incorrect invalid choice.",
            inputs.task.bet.id,
            inputs.task.user.id,
            result.answer,
            stop_reason,
        )
    else:
        canonical = _canonical_choice(answer_text_raw, inputs.answer_choices)
        parsed_invalid_choice = canonical is None
        answer_text = canonical if canonical is not None else answer_text_raw
        if parsed_invalid_choice:
            logger.warning(
                "llm_agent returned answer outside allowed choices for bet %s (user %s): answer=%r choices=%s",
                inputs.task.bet.id,
                inputs.task.user.id,
                answer_text_raw,
                list(inputs.answer_choices),
            )

    answer = LLMAnswer(answer_text=answer_text)
    score = exact_match_accuracy(inputs.ground_truth, answer)
    inference_seconds = max(0.0, time.perf_counter() - started_at)
    timing_seconds = _agent_trace_timing_seconds(
        trace=result.trace,
        total_seconds=inference_seconds,
    )
    method = MethodResult(
        name="llm_agent",
        answer=answer,
        attempts=result.attempts,
        attempted_answers=result.attempted_answers,
        score=score,
        prompt=inputs.agent_request.prompt,
        parsed_invalid_choice=parsed_invalid_choice,
        token_usage=None,
        timing_seconds=timing_seconds,
    )
    return AgentMethodResult(method=method, trace=result.trace)


def _build_methods_payload(
    *,
    random_baseline_stats: RandomGroundTruthStats,
    gemini_baseline: MethodResult,
    persistent_adapter: MethodResult,
    agent_method: AgentMethodResult,
    agent_compactor_prepare_seconds: float,
    agent_compactor_ingest_seconds: float,
) -> Dict[str, Dict[str, Any]]:
    gemini_timing_seconds = {
        "total": _coerce_nonnegative_seconds((gemini_baseline.timing_seconds or {}).get("total"))
    }
    adapter_timing_seconds = {
        "total": _coerce_nonnegative_seconds(
            (persistent_adapter.timing_seconds or {}).get("total")
        )
    }
    agent_timing_seconds_raw = dict(agent_method.method.timing_seconds or {"total": 0.0})
    agent_loop_seconds = _coerce_nonnegative_seconds(agent_timing_seconds_raw.get("total"))
    agent_tool_seconds = _coerce_nonnegative_seconds(agent_timing_seconds_raw.get("tool_calls"))
    compactor_prepare_seconds = _coerce_nonnegative_seconds(agent_compactor_prepare_seconds)
    compactor_ingest_seconds = _coerce_nonnegative_seconds(agent_compactor_ingest_seconds)
    compactor_total_seconds = compactor_prepare_seconds + compactor_ingest_seconds
    agent_timing_seconds = {
        "total": agent_loop_seconds + compactor_total_seconds,
        "tool_calls": agent_tool_seconds,
        "compactor": compactor_total_seconds,
    }

    methods = {
        "random_baseline": {
            "score": random_baseline_stats.expected_accuracy,
            "choice_count": random_baseline_stats.choice_count,
            "matching_choices": random_baseline_stats.matching_choices,
        },
        "gemini_baseline": {
            "score": gemini_baseline.score,
            "answer": gemini_baseline.answer.answer_text,
            "attempts": gemini_baseline.attempts,
            "attempted_answers": list(gemini_baseline.attempted_answers),
            "prompt": gemini_baseline.prompt,
            "parsed_invalid_choice": gemini_baseline.parsed_invalid_choice,
            "timing_seconds": gemini_timing_seconds,
        },
        "persistent_adapter": {
            "score": persistent_adapter.score,
            "answer": persistent_adapter.answer.answer_text,
            "attempts": persistent_adapter.attempts,
            "attempted_answers": list(persistent_adapter.attempted_answers),
            "prompt": persistent_adapter.prompt,
            "parsed_invalid_choice": persistent_adapter.parsed_invalid_choice,
            "timing_seconds": adapter_timing_seconds,
        },
        "llm_agent": {
            "score": agent_method.method.score,
            "answer": agent_method.method.answer.answer_text,
            "attempts": agent_method.method.attempts,
            "attempted_answers": list(agent_method.method.attempted_answers),
            "prompt": agent_method.method.prompt,
            "trace": dict(agent_method.trace),
            "parsed_invalid_choice": agent_method.method.parsed_invalid_choice,
            "timing_seconds": agent_timing_seconds,
        },
    }
    if gemini_baseline.token_usage is not None:
        methods["gemini_baseline"]["token_usage"] = dict(gemini_baseline.token_usage)
    if persistent_adapter.token_usage is not None:
        methods["persistent_adapter"]["token_usage"] = dict(persistent_adapter.token_usage)
    if agent_method.method.token_usage is not None:
        methods["llm_agent"]["token_usage"] = dict(agent_method.method.token_usage)
    return methods


def _build_round_payload(
    *,
    task: RoundTask,
    ground_truth: UserGroundTruth,
    methods: Dict[str, Dict[str, Any]],
    answer_choices: Sequence[str],
    retrieved_contexts: Mapping[str, Any],
    compactor_snapshot: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    methods_jsonl = {
        name: {
            key: value
            for key, value in payload.items()
            if key
            not in {
                "prompt",
                "attempted_answers",
                "answer",
                "trace",
                "parsed_invalid_choice",
                "token_usage",
                "timing_seconds",
            }
        }
        for name, payload in methods.items()
    }

    attempts: Dict[str, int] = {}
    for method_name in ("gemini_baseline", "persistent_adapter", "llm_agent"):
        attempts_value = methods.get(method_name, {}).get("attempts")
        if attempts_value is None:
            continue
        attempts[method_name] = int(attempts_value)

    jsonl_record = {
        "timestamp": utcnow_iso(),
        "user_id": task.user.id,
        "bet_id": task.bet.id,
        "contract_id": task.contract.id,
        "round_for_user": task.round_for_user,
        "round_global": task.round_global,
        "ground_truth": ground_truth.answer_text,
        "attempts": attempts,
        "adapter_prompt_mode": "rag",
        "methods": methods_jsonl,
    }

    prompts: Dict[str, str] = {}
    for method_name in ("gemini_baseline", "persistent_adapter", "llm_agent"):
        prompt = methods.get(method_name, {}).get("prompt")
        if isinstance(prompt, str):
            prompts[method_name] = prompt

    scores = {
        "random_baseline": methods_jsonl.get("random_baseline", {}).get("score"),
        "gemini_baseline": methods_jsonl.get("gemini_baseline", {}).get("score"),
        "persistent_adapter": methods_jsonl.get("persistent_adapter", {}).get("score"),
        "llm_agent": methods_jsonl.get("llm_agent", {}).get("score"),
    }

    round_detail = {
        "round_number": task.round_for_user,
        "bet_id": task.bet.id,
        "bet_created_time": task.bet.created_time.isoformat(),
        "bet_amount": safe_float(task.bet.amount),
        "bet_outcome": task.bet.outcome,
        "contract_id": task.contract.id,
        "contract_question": task.contract.question,
        "answer_choices": list(answer_choices),
        "prompts": prompts,
        "ground_truth": ground_truth.model_dump(),
        "scores": scores,
        "methods": methods,
        "retrieved_contexts": dict(retrieved_contexts),
    }
    if compactor_snapshot is not None:
        snapshot = dict(compactor_snapshot)
        round_detail["compactor"] = snapshot
        compactor_jsonl = {
            "step_index": snapshot.get("step_index"),
            "last_cycle_step": snapshot.get("last_cycle_step"),
            "bets_memory_chars": snapshot.get("bets_memory_chars"),
            "comments_memory_chars": snapshot.get("comments_memory_chars"),
            "safe_bets_buffer_count": snapshot.get("safe_bets_buffer_count"),
            "safe_comments_buffer_count": snapshot.get("safe_comments_buffer_count"),
            "round_compactor_total_tokens": snapshot.get("round_compactor_total_tokens"),
            "lifetime_compactor_total_tokens": snapshot.get("lifetime_compactor_total_tokens"),
            "round_compactor_calls": snapshot.get("round_compactor_calls"),
        }
        jsonl_record["compactor"] = compactor_jsonl

    return {
        "detail": round_detail,
        "jsonl_record": jsonl_record,
        "methods": methods,
    }


class Experiment:
    """Evaluate frozen persistent-training test splits with selected checkpoints."""

    def __init__(
        self,
        *,
        session_factory,
        config: PersistentExperimentConfig,
        logger: ExperimentLogger,
        clients: Sequence[GPUWorkerClient],
        user_specs: Sequence[UserEvaluationSpec],
        invalid_user_reasons: Mapping[str, str],
    ) -> None:
        if not clients:
            raise RuntimeError("At least one GPU worker client is required.")
        self._session_factory = session_factory
        self.config = config
        self.logger = logger
        self._clients = list(clients)
        self._user_specs = tuple(user_specs)
        self._user_spec_by_id = {spec.user_id: spec for spec in self._user_specs}
        self._invalid_user_reasons = dict(invalid_user_reasons)
        self._allowed_outcomes = {value.upper() for value in config.allowed_outcome_types}
        self._min_successful_round_fraction_for_commit = validate_min_successful_round_fraction(
            config.min_successful_round_fraction_for_commit
        )

        self._random_ground_truth = RandomGroundTruth()
        self._logger = logging.getLogger(__name__)
        self._metrics_lock = threading.Lock()
        self._aggregates: Dict[str, Any] = {}
        self._worker_round_executors: Dict[int, ThreadPoolExecutor] = {
            id(client): ThreadPoolExecutor(max_workers=3) for client in self._clients
        }
        self._round_runtime_local = threading.local()

    def _build_round_runtime(self) -> RoundThreadRuntime:
        llm_client = GeminiAgentClient.from_env()
        tool_client = AgentToolClient(
            self.config.agent_tool_api_base_url,
            timeout_s=self.config.agent_tool_api_timeout_s,
            request_logging_enabled=self.config.detailed_logging,
        )
        return RoundThreadRuntime(
            agent_llm_client=llm_client,
            gemini_baseline=GeminiOutcomeClient.from_env(),
            agent_runner=AgentRunner(
                self.config.agent_config,
                llm_client=llm_client,
                tool_client=tool_client,
                logger=self._logger,
            ),
        )

    def _round_runtime(self) -> RoundThreadRuntime:
        runtime: Optional[RoundThreadRuntime] = getattr(self._round_runtime_local, "runtime", None)
        if runtime is None:
            runtime = self._build_round_runtime()
            self._round_runtime_local.runtime = runtime
        return runtime

    def _run_gemini_baseline(self, *, inputs: RoundInputs) -> MethodResult:
        runtime = self._round_runtime()
        return run_gemini_baseline(
            client=runtime.gemini_baseline,
            inputs=inputs,
            logger=self._logger,
        )

    def _run_agent_method(self, *, inputs: RoundInputs) -> AgentMethodResult:
        runtime = self._round_runtime()
        return run_agent_method(
            runner=runtime.agent_runner,
            inputs=inputs,
            logger=self._logger,
        )

    def _build_user_compactor(self) -> UserContextCompactor:
        runtime = self._round_runtime()
        return UserContextCompactor(
            config=self.config.compactor_config,
            llm_client=runtime.agent_llm_client,
            logger=self._logger,
        )

    def run(self) -> Dict[str, Any]:
        requested_users = len(self._user_specs)
        self._reset_aggregates(requested_users=requested_users)
        refreshed_at = datetime.now(tz=timezone.utc)
        index_items = [
            (
                StrongUserModel(
                    user_id=spec.user_id,
                    bet_count=spec.split_test_count,
                    comment_count=0,
                    refreshed_at=refreshed_at,
                ),
                idx,
            )
            for idx, spec in enumerate(self._user_specs, start=1)
        ]
        coordinator = WorkerCoordinator(
            clients=self._clients,
            session_factory=self._session_factory,
            log_func=self._log_user_result,
            logger=self._logger,
        )

        def process_user_wrapper(
            strong_user: StrongUserModel,
            list_index: int,
            client: GPUWorkerClient,
            adapter_id: str,
            session: Session,
        ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
            spec = self._user_spec_by_id.get(strong_user.user_id)
            if spec is None:
                raise RuntimeError(
                    f"Missing evaluation spec for user '{strong_user.user_id}' in worker callback."
                )
            return self._process_user(
                spec=spec,
                list_index=list_index,
                session=session,
                client=client,
                adapter_id=adapter_id,
            )

        try:
            coordinator.run(index_items, process_user_wrapper)
            return self._snapshot_metrics()
        finally:
            for executor in self._worker_round_executors.values():
                executor.shutdown(wait=True)

    def _process_user(
        self,
        *,
        spec: UserEvaluationSpec,
        list_index: int,
        session: Session,
        client: GPUWorkerClient,
        adapter_id: str,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        user = get_user_context(session, spec.user_id)
        client.load_adapter_checkpoint(adapter_id=adapter_id, tag=spec.checkpoint_tag)
        client.set_lora_scale(adapter_id=adapter_id, lambda_value=spec.lambda_value)

        user_payload = {
            "user_id": user.id,
            "username": user.username,
            "rank_in_eval_order": list_index,
            "profile": build_rag_user_context(user)["user_profile"],
            "checkpoint_tag": spec.checkpoint_tag,
            "selected_epoch_index": spec.selected_epoch_index,
            "lambda_value": spec.lambda_value,
            "checkpoint_selection_reason": spec.checkpoint_selection_reason,
            "adapter_prompt_mode": "rag",
            "split_test_count": spec.split_test_count,
            "test_count_after_limit": spec.test_count_after_limit,
            "training_time_seconds": spec.training_time_seconds,
            "training_token_usage": dict(spec.training_token_usage),
            "rounds": [],
        }

        failed_rounds = 0
        skipped_rounds = 0
        round_errors: List[Dict[str, Any]] = []
        results: Dict[int, Dict[str, Any]] = {}
        compactor = self._build_user_compactor()

        for round_number, bet_id in enumerate(spec.test_ids, start=1):
            try:
                bet, _ = get_bet_context(session, bet_id)
                if bet.user_id != spec.user_id:
                    raise RuntimeError(
                        f"Bet '{bet_id}' belongs to user '{bet.user_id}', expected '{spec.user_id}'."
                    )
                contract = get_contract_context(session, bet.contract_id)
                if not is_supported_contract(contract, self._allowed_outcomes):
                    skipped_rounds += 1
                    round_errors.append(
                        {
                            "round_number": round_number,
                            "bet_id": bet_id,
                            "contract_id": contract.id,
                            "error_type": "UnsupportedOutcomeType",
                            "reason": f"Contract outcome type '{contract.outcome_type}' is not enabled.",
                            "skipped": True,
                        }
                    )
                    continue
                task = RoundTask(
                    user=user,
                    contract=contract,
                    bet=bet,
                    round_for_user=round_number,
                    round_global=round_number,
                )
                outcome = self._execute_round(
                    task=task,
                    session=session,
                    client=client,
                    adapter_id=adapter_id,
                    spec=spec,
                    compactor=compactor,
                )
                results[round_number] = outcome
            except ContextLookupError as err:
                failed_rounds += 1
                round_errors.append(
                    {
                        "round_number": round_number,
                        "bet_id": bet_id,
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                self._logger.error(
                    "Round %s for user %s failed context lookup for bet %s: %s",
                    round_number,
                    spec.user_id,
                    bet_id,
                    err,
                )
            except Exception as err:
                failed_rounds += 1
                round_errors.append(
                    {
                        "round_number": round_number,
                        "bet_id": bet_id,
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                self._logger.warning(
                    "Round %s for user %s failed unexpectedly (bet %s). Moving to next round: %r",
                    round_number,
                    spec.user_id,
                    bet_id,
                    err,
                )

        metrics, round_records = self._aggregate_round_results(
            results=results,
            user_payload=user_payload,
            failed_rounds=failed_rounds,
            skipped_rounds=skipped_rounds,
            spec=spec,
        )
        return metrics, round_records, user_payload, round_errors

    def _execute_round(
        self,
        *,
        task: RoundTask,
        session: Session,
        client: GPUWorkerClient,
        adapter_id: str,
        spec: UserEvaluationSpec,
        compactor: UserContextCompactor,
    ) -> Dict[str, Any]:
        compactor_prepare_started_at = time.perf_counter()
        compactor.begin_round(as_of_time=task.bet.created_time)
        compacted_bets_memory, compacted_comments_memory = compactor.get_compacted_context()
        compactor_prepare_seconds = max(0.0, time.perf_counter() - compactor_prepare_started_at)

        inputs = _build_round_inputs(
            session=session,
            task=task,
            adapter_id=adapter_id,
            lambda_value=spec.lambda_value,
            config=self.config,
            allowed_outcomes=self._allowed_outcomes,
            compacted_bets_memory=compacted_bets_memory,
            compacted_comments_memory=compacted_comments_memory,
        )

        random_baseline_stats = compute_random_ground_truth(
            self._random_ground_truth,
            ground_truth=inputs.ground_truth,
            answer_choices=inputs.answer_choices,
        )
        if random_baseline_stats is None:
            raise RuntimeError(f"Random baseline could not compute probability for bet {task.bet.id}")

        round_executor = self._worker_round_executors.get(id(client))
        if round_executor is None:
            raise RuntimeError(
                f"No round executor registered for worker client '{client.worker_url}'."
            )

        future_to_method = {
            round_executor.submit(
                self._run_gemini_baseline,
                inputs=inputs,
            ): "gemini_baseline",
            round_executor.submit(
                run_adapter_method,
                client=client,
                inputs=inputs,
                logger=self._logger,
            ): "persistent_adapter",
            round_executor.submit(
                self._run_agent_method,
                inputs=inputs,
            ): "llm_agent",
        }

        method_results: Dict[str, Any] = {}
        failures: List[str] = []
        for future in as_completed(future_to_method):
            method_name = future_to_method[future]
            try:
                method_results[method_name] = future.result()
            except Exception as exc:
                self._logger.warning(
                    "Method '%s' failed for bet %s (user %s): %r",
                    method_name,
                    task.bet.id,
                    task.user.id,
                    exc,
                )
                failures.append(f"{method_name}: {type(exc).__name__}: {exc}")

        if failures:
            raise RuntimeError(
                f"One or more methods failed for bet {task.bet.id}: " + " | ".join(failures)
            )

        gemini_baseline = method_results["gemini_baseline"]
        persistent_adapter = method_results["persistent_adapter"]
        agent_method = method_results["llm_agent"]

        compactor_ingest_started_at = time.perf_counter()
        compactor_snapshot = compactor.ingest_round_from_session(
            session=session,
            user_id=task.user.id,
            as_of_time=task.bet.created_time,
            observed_bet=UserContextCompactor.build_observed_bet_event(
                bet_id=task.bet.id,
                user_id=task.user.id,
                contract_id=task.contract.id,
                created_time=task.bet.created_time,
                answer_text=inputs.ground_truth.answer_text,
                amount=safe_float(task.bet.amount),
                outcome=task.bet.outcome,
                contract_question=task.contract.question,
            ),
        ).model_dump(mode="json")
        compactor_ingest_seconds = max(0.0, time.perf_counter() - compactor_ingest_started_at)
        compactor_round_usage = compactor.round_token_usage()
        agent_method.method.token_usage = _aggregate_agent_trace_token_usage(
            trace=agent_method.trace,
            fallback_prompt=inputs.agent_request.prompt,
            fallback_attempted_answers=agent_method.method.attempted_answers,
            fallback_attempts=max(1, int(agent_method.method.attempts)),
            compactor_usage=compactor_round_usage,
        )

        methods = _build_methods_payload(
            random_baseline_stats=random_baseline_stats,
            gemini_baseline=gemini_baseline,
            persistent_adapter=persistent_adapter,
            agent_method=agent_method,
            agent_compactor_prepare_seconds=compactor_prepare_seconds,
            agent_compactor_ingest_seconds=compactor_ingest_seconds,
        )

        return _build_round_payload(
            task=task,
            ground_truth=inputs.ground_truth,
            methods=methods,
            answer_choices=inputs.answer_choices,
            retrieved_contexts=inputs.retrieved_contexts,
            compactor_snapshot=compactor_snapshot,
        )

    def _aggregate_round_results(
        self,
        *,
        results: Mapping[int, Dict[str, Any]],
        user_payload: Dict[str, Any],
        failed_rounds: int,
        skipped_rounds: int,
        spec: UserEvaluationSpec,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        user_rounds = 0
        method_totals: Dict[str, float] = {}
        method_rounds: Dict[str, int] = {}
        method_invalid_choice_counts: Dict[str, int] = {}
        resources = ExperimentResourceMetrics()
        round_records: List[Dict[str, Any]] = []

        for round_idx in sorted(results):
            result = results[round_idx]
            user_rounds += 1

            methods = result.get("methods", {})
            user_payload["rounds"].append(result["detail"])
            round_records.append(result["jsonl_record"])

            for method_name, payload in methods.items():
                method_score = payload.get("score")
                if method_score is None:
                    continue
                method_totals[method_name] = method_totals.get(method_name, 0.0) + float(method_score)
                method_rounds[method_name] = method_rounds.get(method_name, 0) + 1
                if bool(payload.get("parsed_invalid_choice")):
                    method_invalid_choice_counts[method_name] = (
                        method_invalid_choice_counts.get(method_name, 0) + 1
                    )
                resources.add_round_method(method_name=method_name, payload=payload)

        methods_summary = _build_method_accuracy_summary(
            method_totals=method_totals,
            method_rounds=method_rounds,
            method_invalid_choice_counts=method_invalid_choice_counts,
        )
        resources.add_training_artifact(
            training_time_seconds=spec.training_time_seconds,
            training_token_usage=spec.training_token_usage,
        )
        resource_snapshot = resources.snapshot()
        metrics = {
            "rounds": user_rounds,
            "failed_rounds": failed_rounds,
            "skipped_rounds": skipped_rounds,
            "methods": methods_summary,
            "timing": resource_snapshot["timing"],
            "tokens": resource_snapshot["tokens"],
            "checkpoint_tag": spec.checkpoint_tag,
            "selected_epoch_index": spec.selected_epoch_index,
            "lambda_value": spec.lambda_value,
            "checkpoint_selection_reason": spec.checkpoint_selection_reason,
            "test_ids_count": len(spec.test_ids),
        }
        return metrics, round_records

    def _reset_aggregates(self, *, requested_users: int) -> None:
        errors: Dict[str, Any] = {}
        if self._invalid_user_reasons:
            errors["invalid_users"] = dict(self._invalid_user_reasons)
        self.logger.write_errors(errors)

        self._aggregates = {
            "requested_users": requested_users,
            "method_totals_overall": {},
            "method_rounds_overall": {},
            "method_invalid_choice_counts_overall": {},
            "resources": ExperimentResourceMetrics(),
            "total_rounds": 0,
            "total_failed": 0,
            "total_skipped": 0,
            "per_user_metrics": [],
            "failed_user_ids": [],
            "errors": errors,
        }

    def _write_snapshot_locked(self, *, agg: Mapping[str, Any]) -> Dict[str, Any]:
        methods_with_resources = _build_methods_with_resource_metrics(
            method_totals=agg["method_totals_overall"],
            method_rounds=agg["method_rounds_overall"],
            method_invalid_choice_counts=agg["method_invalid_choice_counts_overall"],
            resources=agg["resources"],
        )
        return dict(
            self.logger.write_metrics_snapshot(
                requested_users=agg["requested_users"],
                per_user_metrics=agg["per_user_metrics"],
                total_rounds=agg["total_rounds"],
                method_totals=agg["method_totals_overall"],
                method_rounds=agg["method_rounds_overall"],
                total_failed=agg["total_failed"],
                failed_users=agg["failed_user_ids"],
                extra={
                    "invalid_user_count": len(self._invalid_user_reasons),
                    "invalid_users": dict(self._invalid_user_reasons),
                    "total_skipped_rounds": agg["total_skipped"],
                    "method_invalid_choice_counts": dict(
                        agg["method_invalid_choice_counts_overall"]
                    ),
                    "methods": methods_with_resources,
                },
            )
        )

    def _snapshot_metrics(self) -> Dict[str, Any]:
        with self._metrics_lock:
            return self._write_snapshot_locked(agg=self._aggregates)

    def _log_user_result(
        self,
        *,
        user_id: str,
        metrics: Dict[str, Any],
        round_records: List[Dict[str, Any]],
        user_payload: Optional[Dict[str, Any]],
        round_errors: Sequence[Mapping[str, Any]],
        user_failed: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        spec = self._user_spec_by_id.get(user_id)
        metrics = dict(metrics)
        if spec is not None:
            metrics.setdefault("checkpoint_tag", spec.checkpoint_tag)
            metrics.setdefault("selected_epoch_index", spec.selected_epoch_index)
            metrics.setdefault("lambda_value", spec.lambda_value)
            metrics.setdefault("checkpoint_selection_reason", spec.checkpoint_selection_reason)
            metrics.setdefault("test_ids_count", len(spec.test_ids))
            metrics.setdefault("training_time_seconds", spec.training_time_seconds)
        default_resources = ExperimentResourceMetrics()
        if spec is not None:
            default_resources.add_training_artifact(
                training_time_seconds=spec.training_time_seconds,
                training_token_usage=spec.training_token_usage,
            )
        default_resource_snapshot = default_resources.snapshot()
        metrics.setdefault("timing", default_resource_snapshot["timing"])
        metrics.setdefault("tokens", default_resource_snapshot["tokens"])
        if user_failed is not None:
            user_failed = dict(user_failed)
            if spec is not None:
                user_failed.setdefault("checkpoint_tag", spec.checkpoint_tag)
                user_failed.setdefault("selected_epoch_index", spec.selected_epoch_index)
                user_failed.setdefault("lambda_value", spec.lambda_value)
                user_failed.setdefault("checkpoint_selection_reason", spec.checkpoint_selection_reason)
                user_failed.setdefault("training_time_seconds", spec.training_time_seconds)
        with self._metrics_lock:
            agg = self._aggregates
            decision = UserCommitDecision.from_metrics(
                metrics,
                min_successful_round_fraction_for_commit=(
                    self._min_successful_round_fraction_for_commit
                ),
            )

            should_record_error = (
                bool(round_errors)
                or user_failed is not None
                or (decision.has_attempted_rounds and not decision.should_commit)
            )
            if should_record_error:
                errors = agg.setdefault("errors", {})
                user_entry = errors.setdefault(user_id, {"rounds": []})
                if round_errors:
                    user_entry.setdefault("rounds", []).extend(round_errors)
                if user_failed:
                    user_entry["user_failed"] = dict(user_failed)
                elif decision.has_attempted_rounds and not decision.should_commit:
                    user_entry["user_failed"] = decision.rejection_payload()
                self.logger.write_errors(errors)

            if not decision.has_attempted_rounds:
                return self._write_snapshot_locked(agg=agg)

            if not decision.should_commit:
                if user_id not in agg["failed_user_ids"]:
                    agg["failed_user_ids"].append(user_id)
                self._logger.warning(
                    "Skipping user %s because successful_round_fraction=%.3f is not greater than %.3f.",
                    user_id,
                    decision.successful_round_fraction or 0.0,
                    self._min_successful_round_fraction_for_commit,
                )
                return self._write_snapshot_locked(agg=agg)

            if round_records:
                self.logger.log_round_batch(round_records)

            if self.config.detailed_logging and user_payload is not None:
                self.logger.write_user_details(user_id, user_payload)

            agg["total_rounds"] += int(metrics.get("rounds", 0))
            agg["total_failed"] += int(metrics.get("failed_rounds", 0))
            agg["total_skipped"] += int(metrics.get("skipped_rounds", 0))

            per_user_timing = {
                method_name: dict(payload)
                for method_name, payload in metrics.get("timing", {}).items()
                if isinstance(method_name, str) and isinstance(payload, Mapping)
            }
            per_user_tokens = {
                method_name: dict(payload)
                for method_name, payload in metrics.get("tokens", {}).items()
                if isinstance(method_name, str) and isinstance(payload, Mapping)
            }
            per_user_entry = {
                "user_id": user_id,
                "rounds": int(metrics.get("rounds", 0)),
                "failed_rounds": int(metrics.get("failed_rounds", 0)),
                "skipped_rounds": int(metrics.get("skipped_rounds", 0)),
                "checkpoint_tag": metrics.get("checkpoint_tag"),
                "selected_epoch_index": metrics.get("selected_epoch_index"),
                "lambda_value": metrics.get("lambda_value"),
                "checkpoint_selection_reason": metrics.get("checkpoint_selection_reason"),
                "test_ids_count": metrics.get("test_ids_count"),
                "scores": _build_per_user_scores(metrics),
                "timing": per_user_timing,
                "tokens": per_user_tokens,
            }
            agg["per_user_metrics"].append(per_user_entry)

            for method_name, info in metrics.get("methods", {}).items():
                total_correct = float(info.get("total_correct", 0.0))
                method_rounds = int(info.get("rounds", 0))
                invalid_choice_count = int(info.get("invalid_choice_count", 0))
                agg["method_totals_overall"][method_name] = agg["method_totals_overall"].get(
                    method_name, 0.0
                ) + total_correct
                agg["method_rounds_overall"][method_name] = agg["method_rounds_overall"].get(
                    method_name, 0
                ) + method_rounds
                agg["method_invalid_choice_counts_overall"][method_name] = agg[
                    "method_invalid_choice_counts_overall"
                ].get(method_name, 0) + invalid_choice_count

            agg["resources"].merge_metrics(
                {
                    "timing": metrics.get("timing", {}),
                    "tokens": metrics.get("tokens", {}),
                }
            )

            return self._write_snapshot_locked(agg=agg)


__all__ = [
    "Experiment",
    "PersistentExperimentConfig",
]
