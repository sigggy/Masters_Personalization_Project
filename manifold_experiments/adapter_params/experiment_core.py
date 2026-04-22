from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from manifold_common.models import StrongUser as StrongUserModel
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
from manifold_experiments.common.loss import exact_match_accuracy
from manifold_experiments.common.user_commit_policy import (
    UserCommitDecision,
    validate_min_successful_round_fraction,
)
from manifold_experiments.main_experiment.experiment_helpers import (
    compute_random_ground_truth,
    fetch_strong_users,
    fetch_user_bets,
    is_supported_contract,
)
from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient
from manifold_experiments.main_experiment.prompt import Prompt
from manifold_experiments.main_experiment.worker_coordinator import WorkerCoordinator

from .experiment_helpers import (
    RoundTask,
    build_methods_payload,
    build_round_payload,
    mean,
    safe_float,
)


@dataclass
class ModelProfile:
    """Metadata about the LLM/LoRA setup recorded in manifests."""

    parameters: str = "7.6B"
    context_length: int = 32768
    embedding_length: int = 3584
    quantization: str = "Q4_K_M"


@dataclass
class ExperimentConfig:
    """Tunable settings controlling dataset selection and logging."""

    strong_user_limit: int = 30
    user_ids: Optional[Tuple[str, ...]] = None
    max_bets_per_user: Optional[int] = 1000
    top_k_contexts: int = 5
    total_context_token_budget: int = 3400
    max_comment_chars: int = 900
    allowed_outcome_types: Tuple[str, ...] = ("BINARY", "MULTIPLE_CHOICE")
    train_split_ratio: float = 0.75
    deterministic_eval: bool = True
    run_name: Optional[str] = "adapter-params-long-sweep-4"
    notes: Optional[str] = ""
    detailed_logging: bool = False
    min_successful_round_fraction_for_commit: float = 0.5
    lora_params: Optional[Dict[str, Any]] = None
    model_profile: ModelProfile = field(default_factory=ModelProfile)

    def to_manifest(self) -> Dict[str, Any]:
        data = asdict(self)  # type: ignore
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


def run_method(
    name: str,
    *,
    client: GPUWorkerClient,
    prompt: str,
    answer_choices: List[str],
    adapter_id: str,
    use_adapter: bool,
    deterministic: bool = False,
    ground_truth: "UserGroundTruth",
) -> MethodResult:
    resp = client.generate(
        prompt=prompt,
        answer_choices=answer_choices,
        adapter_id=adapter_id,
        use_adapter=use_adapter,
        deterministic=deterministic,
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


class Experiment:
    """Runs the adapter-params experiment for a single hyperparameter setting."""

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
        self._round_counter = 0

    def _reset_aggregates(self, requested_users: int) -> None:
        self._aggregates = {
            "requested_users": requested_users,
            "method_totals_overall": {},
            "method_rounds_overall": {},
            "train_method_totals_overall": {},
            "train_method_rounds_overall": {},
            "total_rounds": 0,
            "train_total_rounds": 0,
            "total_failed": 0,
            "per_user_metrics": [],
            "failed_user_ids": [],
            "errors": {},
        }

    def _snapshot_metrics(self) -> Dict[str, Any]:
        with self._metrics_lock:
            eval_rounds = self._aggregates["method_rounds_overall"].get("llm_lora", 0)
            train_rounds = self._aggregates["train_method_rounds_overall"].get("llm_lora", 0)
            eval_lora = (
                self._aggregates["method_totals_overall"].get("llm_lora", 0.0) / eval_rounds
                if eval_rounds
                else None
            )
            train_lora = (
                self._aggregates["train_method_totals_overall"].get("llm_lora", 0.0) / train_rounds
                if train_rounds
                else None
            )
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
                        "llm_lora_eval_score": eval_lora,
                        "llm_lora_train_score": train_lora,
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

            eval_rounds = agg["method_rounds_overall"].get("llm_lora", 0)
            train_rounds = agg["train_method_rounds_overall"].get("llm_lora", 0)
            eval_lora = (
                agg["method_totals_overall"].get("llm_lora", 0.0) / eval_rounds
                if eval_rounds
                else None
            )
            train_lora = (
                agg["train_method_totals_overall"].get("llm_lora", 0.0) / train_rounds
                if train_rounds
                else None
            )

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
                            "llm_lora_eval_score": eval_lora,
                            "llm_lora_train_score": train_lora,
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
                            "llm_lora_eval_score": eval_lora,
                            "llm_lora_train_score": train_lora,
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
                "llm_lora_eval_score": metrics.get("methods", {}).get("llm_lora", {}).get("accuracy"),
                "llm_lora_train_score": metrics.get("train_methods", {}).get("llm_lora", {}).get("accuracy"),
                "random_baseline_score": metrics.get("methods", {}).get("random_baseline", {}).get("accuracy"),
                "failed_rounds": metrics.get("failed_rounds", 0),
                "train_rounds": user_payload.get("train_rounds") if user_payload else None,
                "test_rounds": user_payload.get("test_rounds") if user_payload else None,
            }
            agg["per_user_metrics"].append(per_user_entry)

            for method_name, info in metrics.get("methods", {}).items():
                agg["method_totals_overall"][method_name] = agg["method_totals_overall"].get(
                    method_name, 0.0
                ) + info.get("total_correct", 0.0)
                agg["method_rounds_overall"][method_name] = agg["method_rounds_overall"].get(
                    method_name, 0
                ) + info.get("rounds", 0)

            agg["train_total_rounds"] += metrics.get("train_rounds", 0)
            for method_name, info in metrics.get("train_methods", {}).items():
                agg["train_method_totals_overall"][method_name] = agg["train_method_totals_overall"].get(
                    method_name, 0.0
                ) + info.get("total_correct", 0.0)
                agg["train_method_rounds_overall"][method_name] = agg["train_method_rounds_overall"].get(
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
                    extra={
                        "llm_lora_eval_score": eval_lora,
                        "llm_lora_train_score": train_lora,
                    },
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
            "train_rounds": 0,
            "test_rounds": 0,
            "rounds": [],
        }

        eligible: List[Tuple[Any, Any]] = []
        for bet in bets:
            try:
                contract = get_contract_context(session, bet.contract_id)
            except ContextLookupError:
                continue
            if not is_supported_contract(contract, self._allowed_outcomes):
                continue
            eligible.append((bet, contract))

        total_eligible = len(eligible)
        train_cutoff = int(total_eligible * self.config.train_split_ratio)
        train_cutoff = max(0, min(train_cutoff, total_eligible))
        user_payload["train_rounds"] = train_cutoff
        user_payload["test_rounds"] = total_eligible - train_cutoff

        results: Dict[int, Dict[str, Any]] = {}
        round_errors: List[Dict[str, Any]] = []
        failed_rounds = 0

        for idx, (bet, contract) in enumerate(eligible[:train_cutoff], start=1):
            self._round_counter += 1
            task = RoundTask(
                user=user,
                contract=contract,
                bet=bet,
                round_for_user=idx,
                round_global=self._round_counter,
            )
            try:
                outcome = self._execute_round(
                    task,
                    client=client,
                    adapter_id=adapter_id,
                    session=session,
                    train_mode=True,
                )
                results[idx] = outcome
            except Exception as err:
                round_errors.append(
                    {
                        "stage": "train",
                        "round_number": idx,
                        "bet_id": bet.id,
                        "contract_id": contract.id,
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                if isinstance(err, RuntimeError) and "timed out calling" in str(err):
                    self._logger.error(
                        "Train round %s for user %s failed: %s",
                        idx,
                        user.id,
                        err,
                    )
                else:
                    self._logger.exception(
                        "Train round %s for user %s failed: %s",
                        idx,
                        user.id,
                        err,
                    )

        for idx, (bet, contract) in enumerate(eligible[train_cutoff:], start=1):
            round_index = train_cutoff + idx
            self._round_counter += 1
            task = RoundTask(
                user=user,
                contract=contract,
                bet=bet,
                round_for_user=round_index,
                round_global=self._round_counter,
            )

            try:
                outcome = self._execute_round(
                    task,
                    client=client,
                    adapter_id=adapter_id,
                    session=session,
                    train_mode=False,
                )
                results[round_index] = outcome
            except RuntimeError as err:
                failed_rounds += 1
                round_errors.append(
                    {
                        "stage": "eval",
                        "round_number": round_index,
                        "bet_id": bet.id,
                        "contract_id": contract.id,
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                self._logger.error(
                    "Eval round %s for user %s failed: %s",
                    round_index,
                    user.id,
                    err,
                )
            except Exception as err:
                failed_rounds += 1
                round_errors.append(
                    {
                        "stage": "eval",
                        "round_number": round_index,
                        "bet_id": bet.id,
                        "contract_id": contract.id,
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                if isinstance(err, RuntimeError) and "timed out calling" in str(err):
                    self._logger.error(
                        "Eval round %s for user %s failed: %s",
                        round_index,
                        user.id,
                        err,
                    )
                else:
                    self._logger.exception(
                        "Unexpected error while evaluating round %s for user %s.",
                        round_index,
                        user.id,
                        err,
                    )
        if failed_rounds:
            self._logger.warning(
                "User %s completed with %s failed eval rounds (adapter %s).",
                user.id,
                failed_rounds,
                adapter_id,
            )

        metrics, round_records = self._aggregate_round_results(
            results,
            user_payload,
            failed_rounds,
        )
        return metrics, round_records, user_payload, round_errors

    def _execute_round(
        self,
        task: RoundTask,
        *,
        client: GPUWorkerClient,
        adapter_id: str,
        session: Session,
        train_mode: bool,
    ) -> Dict[str, Any]:
        ground_truth, _, _ = get_user_ground_truth(session, task.bet.id)

        prompt_builder = Prompt(
            session,
            max_comment_chars=self.config.max_comment_chars,
            context_token_budget=self.config.total_context_token_budget,
        )
        fallback_budget = max(1, self.config.total_context_token_budget // 2)
        if fallback_budget >= self.config.total_context_token_budget:
            fallback_budget = None
        lora_prompt, short_lora_prompt = prompt_builder.build_with_context(
            user=task.user,
            contract=task.contract,
            before_time=task.bet.created_time,
            top_k=self.config.top_k_contexts,
            allowed_outcomes=self._allowed_outcomes,
            fallback_budget=fallback_budget,
        )
        answer_choices = prompt_builder.answer_choices()

        random_baseline_stats = compute_random_ground_truth(
            self._random_ground_truth,
            ground_truth=ground_truth,
            answer_choices=answer_choices,
        )
        if random_baseline_stats is None:
            raise RuntimeError(f"Random baseline could not compute probability for bet {task.bet.id}")

        lora_method = run_method(
            "llm_lora",
            client=client,
            prompt=lora_prompt,
            answer_choices=answer_choices,
            adapter_id=adapter_id,
            use_adapter=True,
            deterministic=(not train_mode and self.config.deterministic_eval),
            ground_truth=ground_truth,
        )

        did_train = False
        if train_mode:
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
            did_train = True

        if not train_mode:
            assert not did_train, "train_step should never run during eval."

        contexts = prompt_builder.retrieved_contexts()
        bet_contexts = contexts.get("context", {}).get("bets_context", [])
        similarity_avg = mean([safe_float(ctx.get("similarity")) for ctx in bet_contexts])

        methods = build_methods_payload(
            random_baseline_stats=random_baseline_stats,
            llm_lora_stage_score=lora_method.score,
            llm_lora_answer=lora_method.answer,
            llm_lora_attempts=lora_method.attempts,
            llm_lora_attempted_answers=lora_method.attempted_answers,
            similarity_avg=similarity_avg,
        )

        stage = "train" if train_mode else "eval"
        return build_round_payload(
            task=task,
            ground_truth=ground_truth,
            methods=methods,
            contexts=contexts,
            answer_choices=answer_choices,
            lora_prompt=lora_prompt,
            lora_answer=lora_method.answer,
            lora_attempts=lora_method.attempts,
            lora_score=lora_method.score,
            similarity_avg=similarity_avg,
            split_label=stage,
        )

    def _aggregate_round_results(
        self,
        results: Mapping[int, Dict[str, Any]],
        user_payload: Dict[str, Any],
        failed_rounds: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        eval_rounds = 0
        train_rounds = 0
        eval_method_totals: Dict[str, float] = {}
        eval_method_rounds: Dict[str, int] = {}
        train_method_totals: Dict[str, float] = {}
        train_method_rounds: Dict[str, int] = {}
        round_records: List[Dict[str, Any]] = []

        for round_idx in sorted(results):
            result = results[round_idx]
            methods = result.get("methods", {})
            user_payload["rounds"].append(result["detail"])
            round_records.append(result["jsonl_record"])

            stage = None
            detail = result.get("detail")
            if isinstance(detail, dict):
                stage = detail.get("stage")
            if stage == "train":
                train_rounds += 1
                for method_name, payload in methods.items():
                    method_score = payload.get("score")
                    if method_score is None:
                        continue
                    train_method_totals[method_name] = train_method_totals.get(
                        method_name, 0.0
                    ) + method_score
                    train_method_rounds[method_name] = train_method_rounds.get(method_name, 0) + 1
            else:
                eval_rounds += 1
                for method_name, payload in methods.items():
                    method_score = payload.get("score")
                    if method_score is None:
                        continue
                    eval_method_totals[method_name] = eval_method_totals.get(
                        method_name, 0.0
                    ) + method_score
                    eval_method_rounds[method_name] = eval_method_rounds.get(method_name, 0) + 1

        eval_metrics = {
            name: {
                "total_correct": total,
                "rounds": eval_method_rounds.get(name, 0),
                "accuracy": (total / eval_method_rounds[name]) if eval_method_rounds.get(name) else None,
            }
            for name, total in eval_method_totals.items()
        }
        train_metrics = {
            name: {
                "total_correct": total,
                "rounds": train_method_rounds.get(name, 0),
                "accuracy": (total / train_method_rounds[name]) if train_method_rounds.get(name) else None,
            }
            for name, total in train_method_totals.items()
        }

        metrics = {
            "rounds": eval_rounds,
            "methods": eval_metrics,
            "train_rounds": train_rounds,
            "train_methods": train_metrics,
            "failed_rounds": failed_rounds,
        }
        return metrics, round_records


__all__ = [
    "Experiment",
    "ExperimentConfig",
    "ModelProfile",
    "RoundTask",
]
