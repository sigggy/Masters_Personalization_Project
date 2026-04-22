"""Core experiment logic: data fetching, round execution, metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from concurrent.futures import Future, ThreadPoolExecutor
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, List

from sqlalchemy import select
from sqlalchemy.orm import Session

from manifold_common.models import (
    BetClean as BetModel,
    ContractClean as ContractModel,
    StrongUser as StrongUserModel,
    UserClean as UserModel,
)
from manifold_common.models.context_m import LLMAnswer, UserGroundTruth
from manifold_common.schemas.bets_s import BetClean as BetTable
from manifold_common.schemas.strong_users_s import StrongUser as StrongUserTable

from manifold_experiments.common.context import (
    ContextLookupError,
    build_rag_user_context,
    get_contract_context,
    get_user_context,
    get_user_ground_truth,
)
from manifold_experiments.common.experiment_logger import ExperimentLogger
from manifold_experiments.common.ground_truth import RandomGroundTruth, RandomGroundTruthStats
from manifold_experiments.common.llm import LLM
from manifold_experiments.common.loss import exact_match_accuracy
from manifold_experiments.common.user_commit_policy import (
    UserCommitDecision,
    validate_min_successful_round_fraction,
)
from .prompt import Prompt, BuildPromptRequest


def _utcnow_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _utcnow_date() -> str:
    return datetime.now(tz=timezone.utc).strftime("%d-%m-%Y")


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    nums = [value for value in values if value is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class ModelProfile:
    """Metadata about the LLM/embedding setup recorded in manifests."""

    parameters: str = "7.6B"
    context_length: int = 32768
    embedding_length: int = 3584
    quantization: str = "Q4_K_M"


@dataclass
class ExperimentConfig:
    """Tunable settings controlling dataset selection and logging."""

    strong_user_limit: int = 500
    max_bets_per_user: Optional[int] = 400
    top_k_contexts: int = 6
    allowed_outcome_types: Tuple[str, ...] = ("BINARY", "MULTIPLE_CHOICE")
    max_generation_attempts: int = 3
    run_name: Optional[str] = "overnight-run-11-6"
    embedding_model: Optional[str] = "BCE"
    notes: Optional[str] = ""
    max_parallel_rounds: int = 9
    llm_max_retries: int = 3
    llm_retry_delay: float = 1.0
    detailed_logging: bool = True
    min_successful_round_fraction_for_commit: float = 0.5
    model_profile: ModelProfile = field(default_factory=ModelProfile)

    def to_manifest(self) -> Dict[str, Any]:
        data = asdict(self)
        data["allowed_outcome_types"] = [value for value in self.allowed_outcome_types]
        return data


@dataclass(frozen=True)
class RoundTask:
    user: UserModel
    contract: ContractModel
    bet: BetModel
    round_for_user: int
    round_global: int


class Experiment:
    """Coordinates fetching data, invoking the LLM, and recording metrics."""

    def __init__(
        self,
        session: Session,
        session_factory: Callable[[], Session],
        config: ExperimentConfig,
        *,
        llm: LLM,
        logger: ExperimentLogger,
    ) -> None:
        self.session = session
        self._session_factory = session_factory
        self.config = config
        self.llm = llm
        self.logger = logger
        self._contract_cache: Dict[str, ContractModel] = {}
        self._allowed_outcomes = {value.upper() for value in config.allowed_outcome_types}
        self._min_successful_round_fraction_for_commit = validate_min_successful_round_fraction(
            config.min_successful_round_fraction_for_commit
        )
        self._round_counter = 0
        self._random_ground_truth = RandomGroundTruth()
        self._logger = logging.getLogger(__name__)

    def run(self) -> Dict[str, Any]:
        strong_users = self._fetch_strong_users()
        requested_users = len(strong_users)
        method_totals_overall: Dict[str, float] = {}
        method_rounds_overall: Dict[str, int] = {}
        total_rounds = 0
        total_failed = 0
        per_user_metrics: List[Dict[str, Any]] = []
        errors: Dict[str, Any] = {}
        failed_user_ids: List[str] = []

        latest_summary: Optional[Dict[str, Any]] = None
        for idx, user_summary in enumerate(strong_users, start=1):
            self._logger.info("Starting user %s (position %s of %s)", user_summary.user_id, idx, requested_users)
            try:
                metrics, round_records, user_payload, round_errors = self._process_user(user_summary, list_index=idx)
            except Exception as err:  # pragma: no cover - defensive logging
                self._logger.exception("Encountered an error while processing user %s; skipping to next user.", user_summary.user_id)
                user_entry = errors.setdefault(user_summary.user_id, {"rounds": []})
                user_entry["user_failed"] = {
                    "error_type": type(err).__name__,
                    "reason": str(err),
                }
                if user_summary.user_id not in failed_user_ids:
                    failed_user_ids.append(user_summary.user_id)
                self.logger.write_errors(errors)
                continue
            decision = UserCommitDecision.from_metrics(
                metrics,
                min_successful_round_fraction_for_commit=(
                    self._min_successful_round_fraction_for_commit
                ),
            )
            if round_errors or (decision.has_attempted_rounds and not decision.should_commit):
                user_entry = errors.setdefault(user_summary.user_id, {"rounds": []})
                if round_errors:
                    user_entry["rounds"].extend(round_errors)
                if decision.has_attempted_rounds and not decision.should_commit:
                    user_entry["user_failed"] = decision.rejection_payload()
                self.logger.write_errors(errors)

            if not decision.has_attempted_rounds:
                continue

            if not decision.should_commit:
                if user_summary.user_id not in failed_user_ids:
                    failed_user_ids.append(user_summary.user_id)
                self._logger.warning(
                    "Skipping user %s because successful_round_fraction=%.3f is not greater than %.3f.",
                    user_summary.user_id,
                    decision.successful_round_fraction or 0.0,
                    self._min_successful_round_fraction_for_commit,
                )
                continue

            for record in round_records:
                self.logger.log_round(record)

            per_user_metrics.append(
                {
                    "user_id": user_summary.user_id,
                    "rounds": metrics["rounds"],
                    "llm_rag_baseline_score": metrics["methods"].get("llm_rag_baseline", {}).get("accuracy"),
                    "llm_baseline_score": metrics["methods"].get("llm_baseline", {}).get("accuracy"),
                    "random_baseline_score": metrics["methods"].get("random_baseline", {}).get("accuracy"),
                    "failed_rounds": metrics.get("failed_rounds", 0),
                }
            )
            total_rounds += metrics["rounds"]
            total_failed += metrics.get("failed_rounds", 0)
            for method_name, info in metrics["methods"].items():
                method_totals_overall[method_name] = (
                    method_totals_overall.get(method_name, 0.0)
                    + info.get("total_correct", 0.0)
                )
                method_rounds_overall[method_name] = method_rounds_overall.get(
                    method_name, 0
                ) + info.get("rounds", 0)

            latest_summary = dict(
                self.logger.write_metrics_snapshot(
                    requested_users=requested_users,
                    per_user_metrics=per_user_metrics,
                    total_rounds=total_rounds,
                    method_totals=method_totals_overall,
                    method_rounds=method_rounds_overall,
                    total_failed=total_failed,
                    failed_users=failed_user_ids,
                )
            )

            if self.config.detailed_logging:
                self.logger.write_user_details(user_payload["user_id"], user_payload)

        latest_summary = dict(
            self.logger.write_metrics_snapshot(
                requested_users=requested_users,
                per_user_metrics=per_user_metrics,
                total_rounds=total_rounds,
                method_totals=method_totals_overall,
                method_rounds=method_rounds_overall,
                total_failed=total_failed,
                failed_users=failed_user_ids,
            )
        )
        return latest_summary

    def _process_user(
        self,
        strong_user: StrongUserModel,
        *,
        list_index: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        user = get_user_context(self.session, strong_user.user_id)
        bets = self._fetch_user_bets(user.id)

        user_payload = {
            "user_id": user.id,
            "username": user.username,
            "rank_in_strong_user_list": list_index,
            "profile": build_rag_user_context(user)["user_profile"],
            "rounds": [],
        }

        failed_rounds = 0
        round_errors: List[Dict[str, Any]] = []
        round_metadata: Dict[int, Dict[str, str]] = {}

        tasks: List[Tuple[int, Future]] = []
        workers = max(1, self.config.max_parallel_rounds or 1)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            round_counter_for_user = 0
            for bet in bets:
                contract = self._contract_cache.get(bet.contract_id)
                if contract is None:
                    try:
                        contract = get_contract_context(self.session, bet.contract_id)
                    except ContextLookupError:
                        continue
                    self._contract_cache[bet.contract_id] = contract

                if not self._is_supported_contract(contract):
                    continue

                round_counter_for_user += 1
                self._round_counter += 1
                round_global = self._round_counter

                task = RoundTask(
                    user=user,
                    contract=contract,
                    bet=bet,
                    round_for_user=round_counter_for_user,
                    round_global=round_global,
                )

                round_metadata[round_counter_for_user] = {
                    "bet_id": bet.id,
                    "contract_id": contract.id,
                }

                future = executor.submit(self._execute_round, task)
                tasks.append((round_counter_for_user, future))

        results: Dict[int, Dict[str, Any]] = {}
        for round_idx, future in tasks:
            try:
                outcome = future.result()
            except RuntimeError as err:
                failed_rounds += 1
                meta = round_metadata.get(round_idx, {})
                round_errors.append(
                    {
                        "round_number": round_idx,
                        "bet_id": meta.get("bet_id"),
                        "contract_id": meta.get("contract_id"),
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                self._logger.error(
                    "Round %s for user %s failed: %s",
                    round_idx,
                    user.id,
                    err,
                )
                continue
            except Exception as err:
                failed_rounds += 1
                meta = round_metadata.get(round_idx, {})
                round_errors.append(
                    {
                        "round_number": round_idx,
                        "bet_id": meta.get("bet_id"),
                        "contract_id": meta.get("contract_id"),
                        "error_type": type(err).__name__,
                        "reason": str(err),
                    }
                )
                self._logger.exception(
                    "Unexpected error while executing round %s for user %s.",
                    round_idx,
                    user.id,
                )
                continue

            if not outcome:
                failed_rounds += 1
                meta = round_metadata.get(round_idx, {})
                round_errors.append(
                    {
                        "round_number": round_idx,
                        "bet_id": meta.get("bet_id"),
                        "contract_id": meta.get("contract_id"),
                        "error_type": "EmptyOutcome",
                        "reason": "Round returned empty outcome",
                    }
                )
                continue

            results[round_idx] = outcome

        metrics, round_records = self._aggregate_round_results(
            results, user_payload, failed_rounds
        )
        return metrics, round_records, user_payload, round_errors

    def _execute_round(self, task: RoundTask) -> Dict[str, Any]:
        session: Session = self._session_factory()
        try:
            ground_truth, _, _ = get_user_ground_truth(session, task.bet.id)

            # 0) Build the default prompt (no context) once.
            default_prompt_builder = Prompt(session)
            default_prompt_text = default_prompt_builder.build(
                BuildPromptRequest(
                    user=task.user,
                    contract=task.contract,
                    before_time=task.bet.created_time,
                    mode="default",
                    top_k=self.config.top_k_contexts,
                )
            )
            answer_choices = default_prompt_builder.answer_choices()

            # 1) Get the random Baseline 
            random_baseline_stats = self._compute_random_ground_truth(
                ground_truth=ground_truth,
                answer_choices=answer_choices,
            )

            if random_baseline_stats is None:
                raise RuntimeError(f"Random baseline could not compute probability for bet {task.bet.id}")

            # 2) LLM baseline (no RAG context).
            baseline_llm_answer: Optional[LLMAnswer] = None
            for _ in range(self.config.max_generation_attempts):
                baseline_response = self.llm.generate(default_prompt_text)
                normalized_baseline = default_prompt_builder.verify(baseline_response)
                if normalized_baseline:
                    baseline_llm_answer = LLMAnswer(answer_text=normalized_baseline)
                    break
            llm_baseline_score = exact_match_accuracy(ground_truth, baseline_llm_answer)
            if baseline_llm_answer is None:
                raise RuntimeError(f"LLM baseline failed verification for bet {task.bet.id}")

            # 3) LLM with RAG context.
            rag_prompt_builder = Prompt(session)
            rag_prompt_text = rag_prompt_builder.build(
                BuildPromptRequest(
                    user=task.user,
                    contract=task.contract,
                    before_time=task.bet.created_time,
                    mode="rag",
                    top_k=self.config.top_k_contexts,
                )
            )
            rag_attempts = 0
            rag_llm_answer: Optional[LLMAnswer] = None
            for _ in range(self.config.max_generation_attempts):
                rag_attempts += 1
                rag_response = self.llm.generate(rag_prompt_text)
                normalized_rag = rag_prompt_builder.verify(rag_response)
                if normalized_rag:
                    rag_llm_answer = LLMAnswer(answer_text=normalized_rag)
                    break
            contexts = rag_prompt_builder.retrieved_contexts()
            bet_contexts = contexts.get("context", {}).get("bets_context", [])
            similarity_avg = _mean(
                [_safe_float(ctx.get("similarity")) for ctx in bet_contexts]
            )
            llm_rag_score = exact_match_accuracy(ground_truth, rag_llm_answer)
            if rag_llm_answer is None:
                raise RuntimeError(f"LLM RAG baseline failed verification for bet {task.bet.id}")


            #* Logging/Aggregating Logic 
            assert random_baseline_stats is not None, "Random baseline stats must be available for logging."
            assert baseline_llm_answer is not None, "LLM baseline answer must exist when logging."
            assert rag_llm_answer is not None, "LLM RAG answer must exist when logging."

            methods = self._build_methods_payload(
                random_baseline_stats=random_baseline_stats,
                llm_baseline_score=llm_baseline_score,
                llm_baseline_answer=baseline_llm_answer,
                llm_baseline_prompt=default_prompt_text,
                llm_rag_score=llm_rag_score,
                llm_rag_answer=rag_llm_answer,
                llm_rag_prompt=rag_prompt_text,
                similarity_avg=similarity_avg,
            )

            return self._build_round_payload(
                task=task,
                ground_truth=ground_truth,
                methods=methods,
                contexts=contexts,
                answer_choices=answer_choices,
                rag_prompt=rag_prompt_text,
                rag_llm_answer=rag_llm_answer,
                rag_attempts=rag_attempts,
                rag_score=llm_rag_score,
                similarity_avg=similarity_avg,
            )
        finally:
            session.close()

    def _is_supported_contract(self, contract: ContractModel) -> bool:
        outcome_type = (contract.outcome_type or "").upper()
        return outcome_type in self._allowed_outcomes

    def _compute_random_ground_truth(
        self,
        *,
        ground_truth: UserGroundTruth,
        answer_choices: Sequence[str],
    ) -> Optional[RandomGroundTruthStats]:
        """Return the deterministic random-ground-truth probability for comparison."""

        return self._random_ground_truth.expected_accuracy(answer_choices, ground_truth)

    def _fetch_strong_users(self) -> List[StrongUserModel]:
        stmt = (
            select(StrongUserTable)
            .order_by(
                StrongUserTable.bet_count.desc(),
                StrongUserTable.comment_count.desc(),
                StrongUserTable.user_id.asc(),
            )
            .limit(self.config.strong_user_limit)
        )

        records = self.session.execute(stmt).scalars().all()
        return [
            StrongUserModel.model_validate(record, from_attributes=True)
            for record in records
        ]

    def _fetch_user_bets(self, user_id: str) -> List[BetModel]:
        stmt = (
            select(BetTable)
            .where(BetTable.user_id == user_id)
            .order_by(BetTable.created_time.asc())
        )
        if self.config.max_bets_per_user:
            stmt = stmt.limit(self.config.max_bets_per_user)

        records = self.session.execute(stmt).scalars().all()
        return [
            BetModel.model_validate(record, from_attributes=True) for record in records
        ]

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

    def _build_methods_payload(
        self,
        *,
        random_baseline_stats: RandomGroundTruthStats,
        llm_baseline_score: float,
        llm_baseline_answer: LLMAnswer,
        llm_baseline_prompt: str,
        llm_rag_score: float,
        llm_rag_answer: LLMAnswer,
        llm_rag_prompt: str,
        similarity_avg: Optional[float],
    ) -> Dict[str, Dict[str, Any]]:
        methods: Dict[str, Dict[str, Any]] = {}
        methods["random_baseline"] = {
            "score": random_baseline_stats.expected_accuracy,
            "choice_count": random_baseline_stats.choice_count,
            "matching_choices": random_baseline_stats.matching_choices,
        }
        methods["llm_baseline"] = {
            "score": llm_baseline_score,
            "answer": llm_baseline_answer.answer_text,
            "prompt": llm_baseline_prompt,
        }
        methods["llm_rag_baseline"] = {
            "score": llm_rag_score,
            "answer": llm_rag_answer.answer_text,
            "prompt": llm_rag_prompt,
            "similarity_avg": similarity_avg,
        }
        return methods

    def _build_round_payload(
        self,
        *,
        task: RoundTask,
        ground_truth: UserGroundTruth,
        methods: Dict[str, Dict[str, Any]],
        contexts: Mapping[str, Any],
        answer_choices: Sequence[str],
        rag_prompt: str,
        rag_llm_answer: Optional[LLMAnswer],
        rag_attempts: int,
        rag_score: float,
        similarity_avg: Optional[float],
    ) -> Dict[str, Any]:
        # Make a filtered copy for JSONL (no prompts)
        methods_jsonl = {
            name: {
                k: v
                for k, v in payload.items()
                if k not in {"prompt"}  # exclude these
            }
            for name, payload in methods.items()
        }

        jsonl_record = {
            "timestamp": _utcnow_iso(),
            "user_id": task.user.id,
            "bet_id": task.bet.id,
            "contract_id": task.contract.id,
            "round_for_user": task.round_for_user,
            "round_global": task.round_global,
            "ground_truth": ground_truth.answer_text,
            "attempts": rag_attempts,
            "similarity_avg": similarity_avg,
            "methods": methods_jsonl,  # use the filtered copy
        }

        round_detail = {
            "round_number": task.round_for_user,
            "bet_id": task.bet.id,
            "bet_created_time": task.bet.created_time.isoformat(),
            "bet_amount": _safe_float(task.bet.amount),
            "bet_outcome": task.bet.outcome,
            "contract_id": task.contract.id,
            "contract_question": task.contract.question,
            "answer_choices": list(answer_choices),
            "prompt": rag_prompt,
            "ground_truth": ground_truth.model_dump(),
            "llm_answer": rag_llm_answer.model_dump() if rag_llm_answer else None,
            "score": rag_score,
            "similarity_avg": similarity_avg,
            "methods": methods,
            "retrieved_contexts": contexts,
        }

        return {
            "detail": round_detail,
            "jsonl_record": jsonl_record,
            "methods": methods,
        }


__all__ = [
    "Experiment",
    "ExperimentConfig",
    "ModelProfile",
    "RoundTask",
    "_utcnow_iso",
    "_utcnow_date",
    "_mean",
    "_safe_float",
]
