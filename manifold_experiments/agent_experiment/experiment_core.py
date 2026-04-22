from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from manifold_common.models import StrongUser as StrongUserModel
from manifold_common.models.context_m import LLMAnswer, UserGroundTruth
from manifold_experiments.agent.compactor import (
    CompactorConfig,
    UserContextCompactor,
)
from manifold_experiments.common.context import (
    ContextLookupError,
    build_rag_user_context,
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
from manifold_experiments.agent import AgentConfig, AgentToolClient, GeminiAgentClient
from manifold_experiments.agent.agent_runner import AgentRequest, AgentRunner
from manifold_experiments.agent.prompt import AgentPrompt, BuildAgentPromptRequest
from manifold_experiments.persistent_experiment.token_usage import (
    COMPACTOR_TOTAL_TOKENS_FIELD as _COMPACTOR_TOTAL_TOKENS_FIELD,
    TOOL_CALL_TOTAL_TOKENS_FIELD as _TOOL_CALL_TOTAL_TOKENS_FIELD,
    accumulate_method_token_usage_totals as _accumulate_method_token_usage_totals,
    aggregate_agent_trace_token_usage as _aggregate_agent_trace_token_usage,
    finalize_method_token_usage_totals as _finalize_method_token_usage_totals,
)
from manifold_experiments.rag.prompt import Prompt as BaselinePrompt

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]
from manifold_experiments.main_experiment.experiment_helpers import (
    RoundTask,
    compute_random_ground_truth,
    fetch_strongest_users,
    fetch_user_bets,
    is_supported_contract,
    safe_float,
    utcnow_iso,
)

_AGENT_METHOD_NAME = "llm_agent"
_TOKEN_USAGE_FIELDS = (
    "total_tokens",
    _TOOL_CALL_TOTAL_TOKENS_FIELD,
    _COMPACTOR_TOTAL_TOKENS_FIELD,
)


@dataclass
class ModelProfile:
    parameters: str = "7.6B"
    context_length: int = 32768
    embedding_length: int = 3584
    quantization: str = "Q4_K_M"


@dataclass
class ExperimentConfig:
    """Tunable settings controlling dataset selection and logging."""

    max_bets_per_user: Optional[int] = 100
    strong_user_limit: int = 1
    allowed_outcome_types: Tuple[str, ...] = ("BINARY", "MULTIPLE_CHOICE")
    run_name: Optional[str] = "agent-compact"
    notes: Optional[str] = "Agent-only run with random baseline"
    detailed_logging: bool = True
    min_successful_round_fraction_for_commit: float = 0.5
    model_profile: ModelProfile = field(default_factory=ModelProfile)

    agent_config: AgentConfig = field(default_factory=AgentConfig)
    agent_tool_api_base_url: str = "http://127.0.0.1:8090"
    agent_tool_api_timeout_s: int = 30
    compactor_config: CompactorConfig = field(default_factory=CompactorConfig)

    def to_manifest(self) -> Dict[str, Any]:
        data = asdict(self)  # type: ignore
        data["agent_config"] = self.agent_config.model_dump()
        data["compactor_config"] = self.compactor_config.model_dump()
        data["allowed_outcome_types"] = [value for value in self.allowed_outcome_types]
        return data


@dataclass
class MethodResult:
    name: str
    answer: LLMAnswer
    attempts: int
    attempted_answers: List[str]
    score: float
    prompt: str
    token_usage: Optional[Dict[str, Any]] = None


@dataclass
class AgentMethodResult:
    method: MethodResult
    trace: Mapping[str, Any]


def run_agent_method(
    name: str,
    *,
    runner: AgentRunner,
    request: AgentRequest,
    ground_truth: "UserGroundTruth",
) -> AgentMethodResult:
    result = runner.run(request)
    answer = LLMAnswer(answer_text=result.answer)
    score = exact_match_accuracy(ground_truth, answer)
    method = MethodResult(
        name=name,
        answer=answer,
        attempts=result.attempts,
        attempted_answers=result.attempted_answers,
        score=score,
        prompt=request.prompt,
    )
    return AgentMethodResult(method=method, trace=result.trace)


def _is_timeout_error(err: Exception) -> bool:
    if isinstance(err, TimeoutError):
        return True
    if requests is not None and isinstance(err, requests.exceptions.Timeout):
        return True
    return False


def _build_timeout_method_result(
    name: str,
    *,
    prompt: str,
    ground_truth: "UserGroundTruth",
    reason: str,
) -> MethodResult:
    answer = LLMAnswer(answer_text="UNKNOWN")
    score = exact_match_accuracy(ground_truth, answer)
    return MethodResult(
        name=name,
        answer=answer,
        attempts=1,
        attempted_answers=[reason],
        score=score,
        prompt=prompt,
    )


def _build_timeout_agent_result(
    name: str,
    *,
    prompt: str,
    ground_truth: "UserGroundTruth",
    reason: str,
) -> AgentMethodResult:
    method = _build_timeout_method_result(
        name,
        prompt=prompt,
        ground_truth=ground_truth,
        reason=reason,
    )
    return AgentMethodResult(method=method, trace={"error": reason})


def run_gemini_baseline(
    name: str,
    *,
    client: GeminiOutcomeClient,
    prompt: str,
    answer_choices: Sequence[str],
    ground_truth: "UserGroundTruth",
) -> MethodResult:
    response = client.generate_outcome(prompt, answer_choices)
    answer_text = response.get("answer") or "UNKNOWN"
    answer = LLMAnswer(answer_text=answer_text)
    score = exact_match_accuracy(ground_truth, answer)
    return MethodResult(
        name=name,
        answer=answer,
        attempts=response.get("attempts", 0),
        attempted_answers=list(response.get("attempted_answers", [])),
        score=score,
        prompt=prompt,
    )


def _coerce_nonnegative_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _finalize_agent_round_token_usage(
    *,
    trace: Mapping[str, Any],
    fallback_prompt: str,
    fallback_attempted_answers: Sequence[str],
    fallback_attempts: int,
    compactor_round_usage: Mapping[str, Any],
) -> Dict[str, Any]:
    base_usage = _aggregate_agent_trace_token_usage(
        trace=trace,
        fallback_prompt=fallback_prompt,
        fallback_attempted_answers=fallback_attempted_answers,
        fallback_attempts=fallback_attempts,
        compactor_usage=compactor_round_usage,
    )
    return {
        field: _coerce_nonnegative_int(base_usage.get(field))
        for field in _TOKEN_USAGE_FIELDS
        if _coerce_nonnegative_int(base_usage.get(field)) > 0 or field == "total_tokens"
    }


def _build_methods_payload(
    *,
    random_baseline_stats: RandomGroundTruthStats,
    agent_method: AgentMethodResult,
    gemini_baseline: MethodResult,
) -> Dict[str, Dict[str, Any]]:
    payload = {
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
        },
        "llm_agent": {
            "score": agent_method.method.score,
            "answer": agent_method.method.answer.answer_text,
            "attempts": agent_method.method.attempts,
            "attempted_answers": list(agent_method.method.attempted_answers),
            "prompt": agent_method.method.prompt,
            "trace": dict(agent_method.trace),
        },
    }
    if agent_method.method.token_usage is not None:
        payload[_AGENT_METHOD_NAME]["token_usage"] = dict(agent_method.method.token_usage)
    return payload


def _step_choice_payload(step: Mapping[str, Any]) -> Dict[str, Any]:
    action = str(step.get("action") or "unknown")
    payload: Dict[str, Any] = {"action": action}
    if action == "tool_call":
        payload.update(
            {
                "tool_name": step.get("tool_name"),
                "tool_args": step.get("tool_args"),
                "tool_result": step.get("tool_result"),
                "warnings": step.get("warnings"),
                "error": step.get("error"),
                "raw_response": step.get("raw_response"),
            }
        )
        return payload

    payload.update(
        {
            "answer": step.get("answer"),
            "answer_in_choices": step.get("answer_in_choices"),
            "answer_empty": step.get("answer_empty"),
            "final_tool_call": step.get("final_tool_call"),
            "final_tool_name": step.get("final_tool_name"),
            "error": step.get("error"),
            "raw_response": step.get("raw_response"),
        }
    )
    return payload


def _context_update_payload(step: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    action = str(step.get("action") or "")
    if action == "tool_call":
        if step.get("tool_result") is not None:
            return {"label": "tool_result", "content": step.get("tool_result")}
        if step.get("error"):
            return {"label": "tool_error", "content": step.get("error")}
    if action == "final" and step.get("error"):
        return {"label": "tool_error", "content": step.get("error")}
    return None


def _text_lines(value: Any) -> List[str]:
    text = str(value or "")
    if not text:
        return []
    return text.splitlines()


def _build_agent_context_evolution(
    *,
    bet_id: str,
    original_prompt: str,
    trace: Mapping[str, Any],
    final_answer: Optional[str],
) -> Dict[str, Any]:
    raw_steps = trace.get("steps")
    if not isinstance(raw_steps, list):
        raw_steps = []

    steps: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_steps):
        if not isinstance(item, Mapping):
            continue

        prompt_used = item.get("prompt")
        if not isinstance(prompt_used, str) or not prompt_used.strip():
            prompt_used = original_prompt
        if not isinstance(prompt_used, str) or not prompt_used.strip():
            prompt_used = original_prompt

        next_context: Optional[str] = None
        if idx + 1 < len(raw_steps):
            next_item = raw_steps[idx + 1]
            if isinstance(next_item, Mapping):
                next_prompt = next_item.get("prompt")
                if isinstance(next_prompt, str) and next_prompt.strip():
                    next_context = next_prompt

        steps.append(
            {
                "step": int(item.get("step") or (idx + 1)),
                "prompt_seen_by_agent_lines": _text_lines(prompt_used),
                "agent_choice": _step_choice_payload(item),
                "context_update_after_choice": _context_update_payload(item),
                "next_prompt_seen_by_agent_lines": _text_lines(next_context),
            }
        )

    return {
        "bet_id": bet_id,
        "final_answer": final_answer,
        "stop_reason": trace.get("stop_reason"),
        "steps_run": trace.get("steps_run"),
        "tool_calls_made": trace.get("tool_calls_made"),
        "original_prompt_lines": _text_lines(original_prompt),
        "steps": steps,
    }


def _build_round_payload(
    *,
    task: RoundTask,
    ground_truth: UserGroundTruth,
    methods: Dict[str, Dict[str, Any]],
    answer_choices: Sequence[str],
) -> Dict[str, Any]:
    methods_jsonl = {
        name: {
            k: v
            for k, v in payload.items()
            if k not in {"prompt", "attempted_answers", "answer", "trace"}
        }
        for name, payload in methods.items()
    }

    attempts: Dict[str, Any] = {}
    agent_attempts = methods.get("llm_agent", {}).get("attempts")
    if agent_attempts is not None:
        attempts["agent"] = agent_attempts
    baseline_attempts = methods.get("gemini_baseline", {}).get("attempts")
    if baseline_attempts is not None:
        attempts["gemini_baseline"] = baseline_attempts

    jsonl_record = {
        "timestamp": utcnow_iso(),
        "user_id": task.user.id,
        "bet_id": task.bet.id,
        "contract_id": task.contract.id,
        "round_for_user": task.round_for_user,
        "round_global": task.round_global,
        "ground_truth": ground_truth.answer_text,
        "attempts": attempts,
        "methods": methods_jsonl,
    }

    prompts: Dict[str, Any] = {}
    agent_prompt = methods.get("llm_agent", {}).get("prompt")
    if agent_prompt:
        prompts["agent"] = agent_prompt
    baseline_prompt = methods.get("gemini_baseline", {}).get("prompt")
    if baseline_prompt:
        prompts["gemini_baseline"] = baseline_prompt

    scores = {
        "random": methods_jsonl.get("random_baseline", {}).get("score"),
    }
    baseline_score = methods_jsonl.get("gemini_baseline", {}).get("score")
    if baseline_score is not None:
        scores["gemini_baseline"] = baseline_score
    agent_score = methods_jsonl.get("llm_agent", {}).get("score")
    if agent_score is not None:
        scores["agent"] = agent_score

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
        "retrieved_contexts": {},
    }
    agent_method = methods.get("llm_agent", {})
    agent_trace = agent_method.get("trace")
    agent_original_prompt = agent_method.get("prompt")
    if isinstance(agent_trace, Mapping) and isinstance(agent_original_prompt, str):
        round_detail["agent_context_evolution"] = _build_agent_context_evolution(
            bet_id=task.bet.id,
            original_prompt=agent_original_prompt,
            trace=agent_trace,
            final_answer=agent_method.get("answer"),
        )

    return {
        "detail": round_detail,
        "jsonl_record": jsonl_record,
        "methods": methods,
    }


class Experiment:
    """Coordinates fetching data, invoking the agent, and recording metrics."""

    def __init__(
        self,
        session: Session,
        session_factory: Callable[[], Session],
        config: ExperimentConfig,
        *,
        logger: ExperimentLogger,
    ) -> None:
        self.session = session
        self._session_factory = session_factory
        self.config = config
        self.logger = logger

        self._allowed_outcomes = {value.upper() for value in config.allowed_outcome_types}
        self._min_successful_round_fraction_for_commit = validate_min_successful_round_fraction(
            config.min_successful_round_fraction_for_commit
        )
        self._random_ground_truth = RandomGroundTruth()
        self._logger = logging.getLogger(__name__)
        self._metrics_lock = threading.Lock()
        self._aggregates: Dict[str, Any] = {}

        llm_client = GeminiAgentClient.from_env()
        self._agent_llm_client = llm_client
        tool_client = AgentToolClient(
            self.config.agent_tool_api_base_url,
            timeout_s=self.config.agent_tool_api_timeout_s,
        )
        self._agent_runner = AgentRunner(
            self.config.agent_config,
            llm_client=llm_client,
            tool_client=tool_client,
            logger=self._logger,
        )
        self._agent_prompt = AgentPrompt(session)
        self._baseline_prompt = BaselinePrompt(session)
        self._gemini_baseline = GeminiOutcomeClient.from_env()

    def _reset_aggregates(self, requested_users: int) -> None:
        self._aggregates = {
            "requested_users": requested_users,
            "method_totals_overall": {},
            "method_rounds_overall": {},
            "method_token_usage_overall": {},
            "total_rounds": 0,
            "total_failed": 0,
            "per_user_metrics": [],
            "failed_user_ids": [],
            "errors": {},
        }

    def _snapshot_metrics(self) -> Dict[str, Any]:
        with self._metrics_lock:
            return dict(
                self.logger.write_metrics_snapshot(
                    requested_users=self._aggregates["requested_users"],
                    per_user_metrics=self._aggregates["per_user_metrics"],
                    total_rounds=self._aggregates["total_rounds"],
                    method_totals=self._aggregates["method_totals_overall"],
                    method_rounds=self._aggregates["method_rounds_overall"],
                    total_failed=self._aggregates["total_failed"],
                    failed_users=self._aggregates["failed_user_ids"],
                    extra={
                        "method_token_usage": _finalize_method_token_usage_totals(
                            self._aggregates["method_token_usage_overall"]
                        )
                    },
                )
            )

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
                            "method_token_usage": _finalize_method_token_usage_totals(
                                agg["method_token_usage_overall"]
                            )
                        },
                    )
                )

            if not decision.should_commit:
                if user_id not in agg["failed_user_ids"]:
                    agg["failed_user_ids"].append(user_id)
                self._logger.warning(
                    "Skipping user %s because successful_round_fraction=%.3f is not greater than %.3f.",
                    user_id,
                    decision.successful_round_fraction or 0.0,
                    self._min_successful_round_fraction_for_commit,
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
                            "method_token_usage": _finalize_method_token_usage_totals(
                                agg["method_token_usage_overall"]
                            )
                        },
                    )
                )

            if round_records:
                self.logger.log_round_batch(round_records)

            if self.config.detailed_logging and user_payload is not None:
                self.logger.write_user_details(user_id, user_payload)

            agg["total_rounds"] += metrics.get("rounds", 0)
            agg["total_failed"] += metrics.get("failed_rounds", 0)

            per_user_entry = {
                "user_id": user_id,
                "rounds": metrics.get("rounds", 0),
                "llm_agent_score": metrics.get("methods", {}).get("llm_agent", {}).get("accuracy"),
                "random_baseline_score": metrics.get("methods", {}).get("random_baseline", {}).get("accuracy"),
                "failed_rounds": metrics.get("failed_rounds", 0),
            }
            agent_usage = (
                metrics.get("method_token_usage", {})
                .get(_AGENT_METHOD_NAME, {})
            )
            per_user_entry["llm_agent_total_tokens"] = _coerce_nonnegative_int(
                agent_usage.get("total_tokens")
            )
            per_user_entry["llm_agent_tool_call_tokens"] = _coerce_nonnegative_int(
                agent_usage.get(_TOOL_CALL_TOTAL_TOKENS_FIELD)
            )
            per_user_entry["llm_agent_compactor_tokens"] = _coerce_nonnegative_int(
                agent_usage.get(_COMPACTOR_TOTAL_TOKENS_FIELD)
            )
            agg["per_user_metrics"].append(per_user_entry)

            for method_name, info in metrics.get("methods", {}).items():
                agg["method_totals_overall"][method_name] = agg["method_totals_overall"].get(
                    method_name, 0.0
                ) + info.get("total_correct", 0.0)
                agg["method_rounds_overall"][method_name] = agg["method_rounds_overall"].get(
                    method_name, 0
                ) + info.get("rounds", 0)

            _accumulate_method_token_usage_totals(
                target_totals=agg["method_token_usage_overall"],
                source_method_token_usage=metrics.get("method_token_usage", {}),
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
                        "method_token_usage": _finalize_method_token_usage_totals(
                            agg["method_token_usage_overall"]
                        )
                    },
                )
            )

    def run(self) -> Dict[str, Any]:
        strong_users = fetch_strongest_users(
            self.session,
            self.config.strong_user_limit,
        )
        requested_users = len(strong_users)
        self._reset_aggregates(requested_users)

        for idx, user_summary in enumerate(strong_users, start=1):
            session = self._session_factory()
            try:
                metrics, round_records, user_payload, round_errors = self._process_user(
                    user_summary,
                    list_index=idx,
                    session=session,
                )
                self._log_user_result(
                    user_id=user_summary.user_id,
                    metrics=metrics,
                    round_records=round_records,
                    user_payload=user_payload,
                    round_errors=round_errors,
                    user_failed=None,
                )
            except Exception as exc:
                self._logger.exception(
                    "Failed while processing user %s: %s",
                    user_summary.user_id,
                    exc,
                )
                self._log_user_result(
                    user_id=user_summary.user_id,
                    metrics={"rounds": 0, "failed_rounds": 1, "methods": {}},
                    round_records=[],
                    user_payload=None,
                    round_errors=[],
                    user_failed={
                        "error_type": type(exc).__name__,
                        "reason": str(exc),
                    },
                )
            finally:
                session.close()

        return self._snapshot_metrics()

    def _process_user(
        self,
        strong_user: StrongUserModel,
        *,
        list_index: int,
        session: Session,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        user = get_user_context(session, strong_user.user_id)
        bets = fetch_user_bets(session, user.id, self.config.max_bets_per_user)

        user_payload = {
            "user_id": user.id,
            "username": user.username,
            "rank_in_strong_user_list": list_index,
            "profile": build_rag_user_context(user)["user_profile"],
            "rounds": [],
        }

        failed_rounds = 0
        round_errors: List[Dict[str, Any]] = []
        results: Dict[int, Dict[str, Any]] = {}
        round_counter_for_user = 0
        compactor = UserContextCompactor(
            config=self.config.compactor_config,
            llm_client=self._agent_llm_client,
            logger=self._logger,
        )

        for bet in bets:
            try:
                contract = get_contract_context(session, bet.contract_id)
            except ContextLookupError:
                continue

            if not is_supported_contract(contract, self._allowed_outcomes):
                continue

            round_counter_for_user += 1
            task = RoundTask(
                user=user,
                contract=contract,
                bet=bet,
                round_for_user=round_counter_for_user,
                round_global=round_counter_for_user,
            )

            try:
                outcome = self._execute_round(task, session=session, compactor=compactor)
                results[round_counter_for_user] = outcome
            except RuntimeError as err:
                failed_rounds += 1
                round_errors.append(
                    {
                        "round_number": round_counter_for_user,
                        "bet_id": bet.id,
                        "contract_id": contract.id,
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                self._logger.error(
                    "Round %s for user %s failed: %s",
                    round_counter_for_user,
                    user.id,
                    err,
                )
                continue
            except Exception as err:
                failed_rounds += 1
                round_errors.append(
                    {
                        "round_number": round_counter_for_user,
                        "bet_id": bet.id,
                        "contract_id": contract.id,
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                self._logger.exception(
                    "Unexpected error while executing round %s for user %s.",
                    round_counter_for_user,
                    user.id,
                )
                continue

        if failed_rounds:
            self._logger.warning(
                "User %s completed with %s failed rounds.",
                user.id,
                failed_rounds,
            )

        metrics, round_records = self._aggregate_round_results(results, user_payload, failed_rounds)
        return metrics, round_records, user_payload, round_errors

    def _execute_round(
        self,
        task: RoundTask,
        *,
        session: Session,
        compactor: UserContextCompactor,
    ) -> Dict[str, Any]:
        compactor.begin_round(as_of_time=task.bet.created_time)
        compacted_bets_memory, compacted_comments_memory = compactor.get_compacted_context()
        ground_truth, _, _ = get_user_ground_truth(session, task.bet.id)

        explore_prompt, final_prompt, agent_answer_choices = self._agent_prompt.build_prompts(
            BuildAgentPromptRequest(
                user=task.user,
                contract=task.contract,
                answer_choices=None,
                compacted_bets_memory=compacted_bets_memory,
                compacted_comments_memory=compacted_comments_memory,
            )
        )
        baseline_prompt = self._baseline_prompt.build_without_context(
            user=task.user,
            contract=task.contract,
            before_time=task.bet.created_time,
        )
        baseline_answer_choices = self._baseline_prompt.answer_choices()

        random_baseline_stats = compute_random_ground_truth(
            self._random_ground_truth,
            ground_truth=ground_truth,
            answer_choices=agent_answer_choices,
        )
        if random_baseline_stats is None:
            raise RuntimeError(f"Random baseline could not compute probability for bet {task.bet.id}")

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
        try:
            agent_method = run_agent_method(
                "llm_agent",
                runner=self._agent_runner,
                request=agent_request,
                ground_truth=ground_truth,
            )
        except Exception as err:
            if not _is_timeout_error(err):
                raise
            reason = f"{type(err).__name__}: {err}"
            self._logger.warning(
                "Agent timed out for bet %s (user %s). Using UNKNOWN.",
                task.bet.id,
                task.user.id,
            )
            agent_method = _build_timeout_agent_result(
                "llm_agent",
                prompt=explore_prompt,
                ground_truth=ground_truth,
                reason=reason,
            )

        try:
            gemini_baseline = run_gemini_baseline(
                "gemini_baseline",
                client=self._gemini_baseline,
                prompt=baseline_prompt,
                answer_choices=baseline_answer_choices,
                ground_truth=ground_truth,
            )
        except Exception as err:
            if not _is_timeout_error(err):
                raise
            reason = f"{type(err).__name__}: {err}"
            self._logger.warning(
                "Gemini baseline timed out for bet %s (user %s). Using UNKNOWN.",
                task.bet.id,
                task.user.id,
            )
            gemini_baseline = _build_timeout_method_result(
                "gemini_baseline",
                prompt=baseline_prompt,
                ground_truth=ground_truth,
                reason=reason,
            )

        compactor_snapshot = compactor.ingest_round_from_session(
            session=session,
            user_id=task.user.id,
            as_of_time=task.bet.created_time,
            observed_bet=UserContextCompactor.build_observed_bet_event(
                bet_id=task.bet.id,
                user_id=task.user.id,
                contract_id=task.contract.id,
                created_time=task.bet.created_time,
                answer_text=ground_truth.answer_text,
                amount=safe_float(task.bet.amount),
                outcome=task.bet.outcome,
                contract_question=task.contract.question,
            ),
        ).model_dump(mode="json")
        compactor_round_usage = compactor.round_token_usage()
        agent_method.method.token_usage = _finalize_agent_round_token_usage(
            trace=agent_method.trace,
            fallback_prompt=agent_request.prompt,
            fallback_attempted_answers=agent_method.method.attempted_answers,
            fallback_attempts=max(1, int(agent_method.method.attempts)),
            compactor_round_usage=compactor_round_usage,
        )

        methods = _build_methods_payload(
            random_baseline_stats=random_baseline_stats,
            agent_method=agent_method,
            gemini_baseline=gemini_baseline,
        )

        round_payload = _build_round_payload(
            task=task,
            ground_truth=ground_truth,
            methods=methods,
            answer_choices=agent_answer_choices,
        )
        round_payload["detail"]["compactor"] = compactor_snapshot
        round_payload["jsonl_record"]["compactor"] = {
            "step_index": compactor_snapshot["step_index"],
            "last_cycle_step": compactor_snapshot["last_cycle_step"],
            "bets_memory_chars": compactor_snapshot["bets_memory_chars"],
            "comments_memory_chars": compactor_snapshot["comments_memory_chars"],
            "safe_bets_buffer_count": compactor_snapshot["safe_bets_buffer_count"],
            "safe_comments_buffer_count": compactor_snapshot["safe_comments_buffer_count"],
            "round_compactor_total_tokens": compactor_snapshot["round_compactor_total_tokens"],
            "lifetime_compactor_total_tokens": compactor_snapshot["lifetime_compactor_total_tokens"],
            "round_compactor_calls": compactor_snapshot["round_compactor_calls"],
        }
        return round_payload

    def _aggregate_round_results(
        self,
        results: Mapping[int, Dict[str, Any]],
        user_payload: Dict[str, Any],
        failed_rounds: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        user_rounds = 0
        method_totals: Dict[str, float] = {}
        method_rounds: Dict[str, int] = {}
        method_token_usage_totals: Dict[str, Dict[str, int]] = {}
        round_records: List[Dict[str, Any]] = []
        evolution_by_bet_id: Dict[str, Dict[str, Any]] = {}

        for round_idx in sorted(results):
            result = results[round_idx]
            user_rounds += 1

            methods = result.get("methods", {})
            detail = result["detail"]
            user_payload["rounds"].append(detail)
            bet_id = detail.get("bet_id")
            evolution = detail.get("agent_context_evolution")
            if isinstance(bet_id, str) and isinstance(evolution, dict):
                evolution_by_bet_id[bet_id] = dict(evolution)
            round_records.append(result["jsonl_record"])

            for method_name, payload in methods.items():
                _accumulate_method_token_usage_totals(
                    target_totals=method_token_usage_totals,
                    source_method_token_usage={method_name: payload.get("token_usage")},
                )
                method_score = payload.get("score")
                if method_score is None:
                    continue
                method_totals[method_name] = method_totals.get(method_name, 0.0) + method_score
                method_rounds[method_name] = method_rounds.get(method_name, 0) + 1

        if evolution_by_bet_id:
            user_payload["agent_context_evolution_by_bet_id"] = evolution_by_bet_id

        method_metrics = {
            name: {
                "total_correct": total,
                "rounds": method_rounds.get(name, 0),
                "accuracy": (total / method_rounds[name]) if method_rounds.get(name) else None,
            }
            for name, total in method_totals.items()
        }
        method_token_usage = _finalize_method_token_usage_totals(method_token_usage_totals)

        metrics = {
            "rounds": user_rounds,
            "methods": method_metrics,
            "failed_rounds": failed_rounds,
            "method_token_usage": method_token_usage,
        }
        return metrics, round_records


__all__ = ["Experiment", "ExperimentConfig", "ModelProfile", "RoundTask"]
