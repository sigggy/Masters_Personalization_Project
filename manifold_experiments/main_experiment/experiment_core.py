from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Sequence

from sqlalchemy.orm import Session

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

from manifold_common.models import (
    StrongUser as StrongUserModel,
)
from manifold_common.models.context_m import LLMAnswer, UserGroundTruth
from manifold_experiments.common.context import (
    ContextLookupError,
    build_rag_user_context,
    get_contract_context,
    get_user_context,
    get_user_ground_truth,
)
from manifold_experiments.common.experiment_logger import ExperimentLogger
from manifold_experiments.common.ground_truth import RandomGroundTruth
from manifold_experiments.common.llm import GeminiOutcomeClient
from manifold_experiments.common.loss import exact_match_accuracy
from manifold_experiments.common.user_commit_policy import (
    UserCommitDecision,
    validate_min_successful_round_fraction,
)
from manifold_experiments.agent import AgentConfig, AgentToolClient, GeminiAgentClient
from manifold_experiments.agent.agent_runner import AgentRequest, AgentRunner
from manifold_experiments.agent.prompt import AgentPrompt, BuildAgentPromptRequest
from manifold_experiments.main_experiment.experiment_helpers import (
    RoundTask,
    build_methods_payload,
    build_round_payload,
    compute_random_ground_truth,
    fetch_strong_users,
    fetch_user_bets,
    is_supported_contract,
)
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient
from manifold_experiments.main_experiment.worker_coordinator import WorkerCoordinator
from .prompt import Prompt, BuildPromptRequest


@dataclass
class ModelProfile:
    parameters: str = "7.6B"
    context_length: int = 32768
    embedding_length: int = 3584
    quantization: str = "Q4_K_M"


@dataclass
class ExperimentConfig:
    """Tunable settings controlling dataset selection and logging."""
    user_ids: Optional[Tuple[str, ...]] = None
    max_bets_per_user: Optional[int] = 1000
    strong_user_limit: int = 100
    top_k_contexts: int = 5
    total_context_token_budget: int = 3200
    max_comment_chars: int = 800
    allowed_outcome_types: Tuple[str, ...] = ("BINARY", "MULTIPLE_CHOICE")
    run_name: Optional[str] = "testing_with_new_agent_and_gemini_baseline"
    notes: Optional[str] = "agent v1 + gem baseline"
    detailed_logging: bool = False
    min_successful_round_fraction_for_commit: float = 0.5
    model_profile: ModelProfile = field(default_factory=ModelProfile)
    agent_config: AgentConfig = field(default_factory=AgentConfig)
    agent_tool_api_base_url: str = "http://127.0.0.1:8090"
    agent_tool_api_timeout_s: int = 30

    def to_manifest(self) -> Dict[str, Any]:
        data = asdict(self) # type: ignore
        data["agent_config"] = self.agent_config.model_dump()
        data["allowed_outcome_types"] = [value for value in self.allowed_outcome_types]
        if self.user_ids is not None:
            data["user_ids"] = list(self.user_ids)
        return data


@dataclass
class MethodResult:
    name: str
    answer: LLMAnswer
    attempts: int
    attempted_answers: List[str]
    score: float
    prompt: str


@dataclass
class AgentMethodResult:
    method: MethodResult
    trace: Mapping[str, Any]


@dataclass
class WorkerThreadRuntime:
    gemini_baseline: GeminiOutcomeClient
    agent_runner: AgentRunner


def run_method(
    name: str,
    *,
    client: GPUWorkerClient,
    prompt: str,
    answer_choices: List[str],
    adapter_id: str,
    use_adapter: bool,
    ground_truth: "UserGroundTruth",
) -> MethodResult:
    resp = client.generate(
        prompt=prompt,
        answer_choices=answer_choices,
        adapter_id=adapter_id,
        use_adapter=use_adapter,
    )
    attempts = int(resp["attempts"])
    answer = LLMAnswer(answer_text=resp["answer"])
    score = exact_match_accuracy(ground_truth, answer)

    return MethodResult(
        name=name,
        answer=answer,
        attempts=attempts,
        attempted_answers=resp.get("attempted_answers", []),
        score=score,
        prompt=prompt,
    )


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


def run_gemini_baseline(
    name: str,
    *,
    client: GeminiOutcomeClient,
    prompt: str,
    answer_choices: List[str],
    ground_truth: "UserGroundTruth",
) -> MethodResult:
    response = client.generate_outcome(prompt, answer_choices)
    answer_text = response.get("answer") or "UNKNOWN"
    answer = LLMAnswer(answer_text=answer_text)
    score = exact_match_accuracy(ground_truth, answer)
    return MethodResult(
        name=name,
        answer=answer,
        attempts=int(response.get("attempts", 0)),
        attempted_answers=list(response.get("attempted_answers", [])),
        score=score,
        prompt=prompt,
    )


def _is_timeout_error(err: Exception) -> bool:
    if isinstance(err, TimeoutError):
        return True
    if requests is not None and isinstance(err, requests.exceptions.Timeout):
        return True
    return False


def _build_timeout_agent_result(
    name: str,
    *,
    prompt: str,
    ground_truth: "UserGroundTruth",
    reason: str,
) -> AgentMethodResult:
    answer = LLMAnswer(answer_text="UNKNOWN")
    score = exact_match_accuracy(ground_truth, answer)
    method = MethodResult(
        name=name,
        answer=answer,
        attempts=1,
        attempted_answers=[reason],
        score=score,
        prompt=prompt,
    )
    return AgentMethodResult(method=method, trace={"error": reason})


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


class Experiment:
    """Coordinates fetching data, invoking GPU LoRA worker, and recording metrics."""

    def __init__(
        self,
        session: Session,
        session_factory: Callable[[], Session],
        config: ExperimentConfig,
        *,
        logger: ExperimentLogger,
        clients: Sequence[GPUWorkerClient],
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
        self._clients = list(clients)
        self._worker_runtime_local = threading.local()

    def _build_worker_runtime(self) -> WorkerThreadRuntime:
        llm_client = GeminiAgentClient.from_env()
        tool_client = AgentToolClient(
            self.config.agent_tool_api_base_url,
            timeout_s=self.config.agent_tool_api_timeout_s,
        )
        return WorkerThreadRuntime(
            gemini_baseline=GeminiOutcomeClient.from_env(),
            agent_runner=AgentRunner(
                self.config.agent_config,
                llm_client=llm_client,
                tool_client=tool_client,
                logger=self._logger,
            ),
        )

    def _worker_runtime(self) -> WorkerThreadRuntime:
        runtime: Optional[WorkerThreadRuntime] = getattr(self._worker_runtime_local, "runtime", None)
        if runtime is None:
            runtime = self._build_worker_runtime()
            self._worker_runtime_local.runtime = runtime
        return runtime


    def _reset_aggregates(self, requested_users: int) -> None:
        """Initialize shared aggregate counters for this run."""
        self._aggregates = {
            "requested_users": requested_users,
            "method_totals_overall": {},
            "method_rounds_overall": {},
            "total_rounds": 0,
            "total_failed": 0,
            "per_user_metrics": [],
            "failed_user_ids": [],
            "errors": {},
        }

    def _snapshot_metrics(self) -> Dict[str, Any]:
        """Write and return the latest metrics snapshot under lock."""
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
        """
        Serialize updates to shared aggregates and disk-backed logs.

        This keeps per-user computation lock-free while ensuring metrics and I/O
        do not interleave when multiple users finish concurrently.
        """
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
                    )
                )

            # Log per-round records in batch to minimize file churn.
            if round_records:
                self.logger.log_round_batch(round_records)

            # Optionally persist per-user detail payload.
            if self.config.detailed_logging and user_payload is not None:
                self.logger.write_user_details(user_id, user_payload)

            # Update aggregate counters.
            agg["total_rounds"] += metrics.get("rounds", 0)
            agg["total_failed"] += metrics.get("failed_rounds", 0)

            per_user_entry = {
                "user_id": user_id,
                "rounds": metrics.get("rounds", 0),
                "llm_baseline_score": metrics.get("methods", {}).get("llm_baseline", {}).get("accuracy"),
                "gemini_baseline_score": metrics.get("methods", {}).get("gemini_baseline", {}).get("accuracy"),
                "llm_rag_score": metrics.get("methods", {}).get("llm_rag", {}).get("accuracy"),
                "llm_lora_score": metrics.get("methods", {}).get("llm_lora", {}).get("accuracy"),
                "llm_agent_score": metrics.get("methods", {}).get("llm_agent", {}).get("accuracy"),
                "random_baseline_score": metrics.get("methods", {}).get("random_baseline", {}).get("accuracy"),
                "failed_rounds": metrics.get("failed_rounds", 0),
            }
            agg["per_user_metrics"].append(per_user_entry)

            for method_name, info in metrics.get("methods", {}).items():
                agg["method_totals_overall"][method_name] = agg["method_totals_overall"].get(
                    method_name, 0.0
                ) + info.get("total_correct", 0.0)
                agg["method_rounds_overall"][method_name] = agg["method_rounds_overall"].get(
                    method_name, 0
                ) + info.get("rounds", 0)

            return dict(
                self.logger.write_metrics_snapshot(
                    requested_users=agg["requested_users"],
                    per_user_metrics=agg["per_user_metrics"],
                    total_rounds=agg["total_rounds"],
                    method_totals=agg["method_totals_overall"],
                    method_rounds=agg["method_rounds_overall"],
                    total_failed=agg["total_failed"],
                    failed_users=agg["failed_user_ids"],
                )
            )

    def run(self) -> Dict[str, Any]:
        strong_users = fetch_strong_users(
            self.session,
            self.config.strong_user_limit,
            user_ids=self.config.user_ids,
        )
        requested_users = len(strong_users)
        self._reset_aggregates(requested_users)

        index_items = [(user_summary, idx) for idx, user_summary in enumerate(strong_users, start=1)]

        coordinator = WorkerCoordinator(
            clients=self._clients,
            session_factory=self._session_factory,
            log_func=self._log_user_result,
            logger=self._logger,
        )

        def process_user_wrapper(
            user_summary: StrongUserModel,
            list_index: int,
            client: GPUWorkerClient,
            adapter_id: str,
            session: Session,
        ):
            return self._process_user(
                user_summary,
                list_index=list_index,
                client=client,
                adapter_id=adapter_id,
                session=session,
            )

        coordinator.run(index_items, process_user_wrapper)
        return self._snapshot_metrics()

    def _process_user(
        self,
        strong_user: StrongUserModel,
        *,
        list_index: int,
        client: GPUWorkerClient,
        adapter_id: str,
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
                outcome = self._execute_round(task, client=client, adapter_id=adapter_id, session=session)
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
                "User %s completed with %s failed rounds (adapter %s).",
                user.id,
                failed_rounds,
                adapter_id,
            )

        metrics, round_records = self._aggregate_round_results(results, user_payload, failed_rounds)
        return metrics, round_records, user_payload, round_errors

    def _execute_round(
        self,
        task: RoundTask,
        *,
        client: GPUWorkerClient,
        adapter_id: str,
        session: Session,
    ) -> Dict[str, Any]:
        ground_truth, _, _ = get_user_ground_truth(session, task.bet.id)

        # 0) Build the default prompt (no context) once.
        default_prompt_builder = Prompt(
            session,
            max_comment_chars=self.config.max_comment_chars,
            context_token_budget=self.config.total_context_token_budget,
        )
        default_prompt = default_prompt_builder.build(
            BuildPromptRequest(
                user=task.user,
                contract=task.contract,
                before_time=task.bet.created_time,
                mode="default",
                top_k=self.config.top_k_contexts,
                allowed_outcomes=self._allowed_outcomes,
            )
        )
        answer_choices = default_prompt_builder.answer_choices()
        runtime = self._worker_runtime()

        # 1) Get the random baseline.
        random_baseline_stats = compute_random_ground_truth(
            self._random_ground_truth,
            ground_truth=ground_truth,
            answer_choices=answer_choices,
        )
        if random_baseline_stats is None:
            raise RuntimeError(f"Random baseline could not compute probability for bet {task.bet.id}")

        # 2) LLM baseline (no LoRA adapter).
        baseline_method = run_method(
            "llm_baseline",
            client=client,
            prompt=default_prompt,
            answer_choices=answer_choices,
            adapter_id=adapter_id,
            use_adapter=False,
            ground_truth=ground_truth,
        )
        try:
            gemini_baseline = run_gemini_baseline(
                "gemini_baseline",
                client=runtime.gemini_baseline,
                prompt=default_prompt,
                answer_choices=answer_choices,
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
                prompt=default_prompt,
                ground_truth=ground_truth,
                reason=reason,
            )

        # 3) LoRA generation with RAG context.
        lora_prompt_builder = Prompt(
            session,
            max_comment_chars=self.config.max_comment_chars,
            context_token_budget=self.config.total_context_token_budget,
        )
        fallback_budget = max(1, self.config.total_context_token_budget // 2)
        if fallback_budget >= self.config.total_context_token_budget:
            fallback_budget = None
        lora_prompt, short_lora_prompt = lora_prompt_builder.build_with_context(
            user=task.user,
            contract=task.contract,
            before_time=task.bet.created_time,
            top_k=self.config.top_k_contexts,
            allowed_outcomes=self._allowed_outcomes,
            fallback_budget=fallback_budget,
        )
        rag_method = run_method(
            "llm_rag",
            client=client,
            prompt=lora_prompt,
            answer_choices=answer_choices,
            adapter_id=adapter_id,
            use_adapter=False,
            ground_truth=ground_truth,
        )

        lora_method = run_method(
            "llm_lora",
            client=client,
            prompt=lora_prompt,
            answer_choices=answer_choices,
            adapter_id=adapter_id,
            use_adapter=True,
            ground_truth=ground_truth,
        )

        agent_prompt_builder = AgentPrompt(session)
        explore_prompt, final_prompt, agent_answer_choices = agent_prompt_builder.build_prompts(
            BuildAgentPromptRequest(
                user=task.user,
                contract=task.contract,
                answer_choices=answer_choices,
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
        try:
            agent_method = run_agent_method(
                "llm_agent",
                runner=runtime.agent_runner,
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
        
        contexts = lora_prompt_builder.retrieved_contexts()
        bets_context = contexts.get("context", {}).get("bets_context", [])
        similarity_avg: Optional[float] = None
        if bets_context:
            similarities = [
                ctx.get("similarity") for ctx in bets_context if ctx.get("similarity") is not None
            ]
            if similarities:
                similarity_avg = sum(similarities) / len(similarities) # type: ignore

        # 4) LoRA training (adapter update lives on the worker).
        ground_truth_payload = json.dumps(
            {"predicted_outcome": ground_truth.answer_text},
            ensure_ascii=False,
        )
        _ = client.train_step(
            prompt=lora_prompt,
            fallback_prompt=short_lora_prompt,
            ground_truth=ground_truth_payload,
            adapter_id=adapter_id,
        )

        # Logging payloads
        extra_methods: Dict[str, Dict[str, Any]] = {
            "llm_agent": {
                "score": agent_method.method.score,
                "answer": agent_method.method.answer.answer_text,
                "attempts": agent_method.method.attempts,
                "attempted_answers": list(agent_method.method.attempted_answers),
                "prompt": agent_method.method.prompt,
                "trace": dict(agent_method.trace),
            }
        }

        methods = build_methods_payload(
            random_baseline_stats=random_baseline_stats,
            llm_baseline_score=baseline_method.score,
            llm_baseline_answer=baseline_method.answer,
            llm_baseline_attempts=baseline_method.attempts,
            llm_baseline_attempted_answers=baseline_method.attempted_answers,
            gemini_baseline_score=gemini_baseline.score,
            gemini_baseline_answer=gemini_baseline.answer,
            gemini_baseline_attempts=gemini_baseline.attempts,
            gemini_baseline_attempted_answers=gemini_baseline.attempted_answers,
            llm_rag_score=rag_method.score,
            llm_rag_answer=rag_method.answer,
            llm_rag_attempts=rag_method.attempts,
            llm_rag_attempted_answers=rag_method.attempted_answers,
            llm_lora_score=lora_method.score,
            llm_lora_answer=lora_method.answer,
            llm_lora_attempts=lora_method.attempts,
            llm_lora_attempted_answers=lora_method.attempted_answers,
            similarity_avg=similarity_avg,
            extra_methods=extra_methods,
        )

        return build_round_payload(
            task=task,
            ground_truth=ground_truth,
            methods=methods,
            contexts=contexts,
            answer_choices=answer_choices,
            lora_prompt=lora_prompt,
            rag_answer=rag_method.answer,
            rag_attempts=rag_method.attempts,
            rag_score=rag_method.score,
            lora_answer=lora_method.answer,
            lora_attempts=lora_method.attempts,
            lora_score=lora_method.score,
            similarity_avg=similarity_avg,
            baseline_prompt=default_prompt,
            baseline_llm_answer=baseline_method.answer,
            baseline_attempts=baseline_method.attempts,
            gemini_baseline_attempts=gemini_baseline.attempts,
        )


    def _aggregate_round_results(
        self,
        results: Mapping[int, Dict[str, Any]],
        user_payload: Dict[str, Any],
        failed_rounds: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        user_rounds = 0
        method_totals: Dict[str, float] = {}
        method_rounds: Dict[str, int] = {}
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
                method_totals[method_name] = method_totals.get(method_name, 0.0) + method_score
                method_rounds[method_name] = method_rounds.get(method_name, 0) + 1

        method_metrics = {
            name: {
                "total_correct": total,
                "rounds": method_rounds.get(name, 0),
                "accuracy": (total / method_rounds[name]) if method_rounds.get(name) else None,
            }
            for name, total in method_totals.items()
        }

        metrics = {
            "rounds": user_rounds,
            "methods": method_metrics,
            "failed_rounds": failed_rounds,
        }
        return metrics, round_records

__all__ = [
    "Experiment",
    "ExperimentConfig",
    "ModelProfile",
    "RoundTask",
]
