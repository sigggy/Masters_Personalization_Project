from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Sequence

from manifold_common.models import (
    BetClean as BetModel,
    ContractClean as ContractModel,
    UserClean as UserModel,
)
from manifold_common.models.context_m import LLMAnswer, UserGroundTruth
from manifold_experiments.common.ground_truth import RandomGroundTruthStats


def utcnow_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def utcnow_date() -> str:
    return datetime.now(tz=timezone.utc).strftime("%d-%m-%Y")


def mean(values: Sequence[Optional[float]]) -> Optional[float]:
    nums = [value for value in values if value is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class RoundTask:
    user: UserModel
    contract: ContractModel
    bet: BetModel
    round_for_user: int
    round_global: int


def build_methods_payload(
    *,
    random_baseline_stats: RandomGroundTruthStats,
    llm_lora_stage_score: float,
    llm_lora_answer: LLMAnswer,
    llm_lora_attempts: int,
    llm_lora_attempted_answers: Sequence[Any],
    similarity_avg: Optional[float],
) -> Dict[str, Dict[str, Any]]:
    methods: Dict[str, Dict[str, Any]] = {}
    methods["random_baseline"] = {
        "score": random_baseline_stats.expected_accuracy,
        "choice_count": random_baseline_stats.choice_count,
        "matching_choices": random_baseline_stats.matching_choices,
    }
    methods["llm_lora"] = {
        "score": llm_lora_stage_score,
        "answer": llm_lora_answer.answer_text,
        "attempts": llm_lora_attempts,
        "attempted_answers": list(llm_lora_attempted_answers),
        "similarity_avg": similarity_avg,
    }
    return methods


def build_round_payload(
    *,
    task: RoundTask,
    ground_truth: UserGroundTruth,
    methods: Dict[str, Dict[str, Any]],
    contexts: Mapping[str, Any],
    answer_choices: Sequence[str],
    lora_prompt: str,
    lora_answer: Optional[LLMAnswer],
    lora_attempts: int,
    lora_score: float,
    similarity_avg: Optional[float],
    split_label: str = "eval",
) -> Dict[str, Any]:
    methods_jsonl = {
        name: {
            k: v
            for k, v in payload.items()
            if k not in {"prompt", "attempted_answers", "answer"}
        }
        for name, payload in methods.items()
    }

    jsonl_record = {
        "timestamp": utcnow_iso(),
        "user_id": task.user.id,
        "bet_id": task.bet.id,
        "contract_id": task.contract.id,
        "round_for_user": task.round_for_user,
        "round_global": task.round_global,
        "ground_truth": ground_truth.answer_text,
        "attempts": {"lora": lora_attempts},
        "similarity_avg": similarity_avg,
        "split": split_label,
        "stage": split_label,
        "methods": methods_jsonl,
    }

    round_detail = {
        "round_number": task.round_for_user,
        "split": split_label,
        "stage": split_label,
        "bet_id": task.bet.id,
        "bet_created_time": task.bet.created_time.isoformat(),
        "bet_amount": safe_float(task.bet.amount),
        "bet_outcome": task.bet.outcome,
        "contract_id": task.contract.id,
        "contract_question": task.contract.question,
        "answer_choices": list(answer_choices),
        "prompt": lora_prompt,
        "ground_truth": ground_truth.model_dump(),
        "llm_answer": lora_answer.model_dump() if lora_answer else None,
        "score": lora_score,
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
    "RoundTask",
    "build_methods_payload",
    "build_round_payload",
    "mean",
    "safe_float",
    "utcnow_date",
    "utcnow_iso",
]
