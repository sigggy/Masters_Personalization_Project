from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from sqlalchemy import select, text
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
from manifold_experiments.common.ground_truth import RandomGroundTruth, RandomGroundTruthStats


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


def is_supported_contract(contract: ContractModel, allowed_outcomes: Set[str]) -> bool:
    outcome_type = (contract.outcome_type or "").upper()
    return outcome_type in allowed_outcomes


def compute_random_ground_truth(
    random_ground_truth: RandomGroundTruth,
    *,
    ground_truth: UserGroundTruth,
    answer_choices: Sequence[str],
) -> Optional[RandomGroundTruthStats]:
    """Return the deterministic random-ground-truth probability for comparison."""

    return random_ground_truth.expected_accuracy(answer_choices, ground_truth)


def fetch_strong_users(
    session: Session,
    limit: int,
    *,
    user_ids: Optional[Sequence[str]] = None,
) -> List[StrongUserModel]:
    if user_ids:
        stmt = (
            select(StrongUserTable)
            .where(StrongUserTable.user_id.in_(user_ids))
            .order_by(
                StrongUserTable.bet_count.desc(),
                StrongUserTable.comment_count.desc(),
                StrongUserTable.user_id.asc(),
            )
        )
    else:
        stmt = (
            select(StrongUserTable)
            .order_by(
                StrongUserTable.bet_count.desc(),
                StrongUserTable.comment_count.desc(),
                StrongUserTable.user_id.asc(),
            )
            .limit(limit)
        )
    records = session.execute(stmt).scalars().all()
    return [StrongUserModel.model_validate(r, from_attributes=True) for r in records]


def fetch_strongest_users(session: Session, limit: int) -> List[StrongUserModel]:
    capped_limit = max(0, int(limit))
    if capped_limit == 0:
        return []

    stmt = text(
        """
        SELECT su.user_id, su.bet_count, su.comment_count, su.refreshed_at
        FROM strongest_users su
        WHERE su.is_active = true
        ORDER BY su.bet_count DESC, su.comment_count DESC, su.user_id ASC
        LIMIT :limit
        """
    )
    rows = session.execute(stmt, {"limit": capped_limit}).mappings().all()
    return [StrongUserModel.model_validate(dict(row)) for row in rows]


def fetch_user_bets(session: Session, user_id: str, max_bets_per_user: Optional[int]) -> List[BetModel]:
    stmt = (
        select(BetTable)
        .where(BetTable.user_id == user_id)
        .order_by(BetTable.created_time.asc())
    )
    if max_bets_per_user:
        stmt = stmt.limit(max_bets_per_user)

    records = session.execute(stmt).scalars().all()
    return [BetModel.model_validate(r, from_attributes=True) for r in records]


def build_methods_payload(
    *,
    random_baseline_stats: RandomGroundTruthStats,
    llm_baseline_score: float,
    llm_baseline_answer: LLMAnswer,
    llm_baseline_attempts: int,
    llm_baseline_attempted_answers: Sequence[Any],
    gemini_baseline_score: float,
    gemini_baseline_answer: LLMAnswer,
    gemini_baseline_attempts: int,
    gemini_baseline_attempted_answers: Sequence[Any],
    llm_rag_score: float,
    llm_rag_answer: LLMAnswer,
    llm_rag_attempts: int,
    llm_rag_attempted_answers: Sequence[Any],
    llm_lora_score: float,
    llm_lora_answer: LLMAnswer,
    llm_lora_attempts: int,
    llm_lora_attempted_answers: Sequence[Any],
    similarity_avg: Optional[float],
    extra_methods: Optional[Mapping[str, Mapping[str, Any]]] = None,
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
        "attempts": llm_baseline_attempts,
        "attempted_answers": list(llm_baseline_attempted_answers),
    }
    methods["gemini_baseline"] = {
        "score": gemini_baseline_score,
        "answer": gemini_baseline_answer.answer_text,
        "attempts": gemini_baseline_attempts,
        "attempted_answers": list(gemini_baseline_attempted_answers),
    }
    methods["llm_rag"] = {
        "score": llm_rag_score,
        "answer": llm_rag_answer.answer_text,
        "attempts": llm_rag_attempts,
        "attempted_answers": list(llm_rag_attempted_answers),
        "similarity_avg": similarity_avg,
    }
    methods["llm_lora"] = {
        "score": llm_lora_score,
        "answer": llm_lora_answer.answer_text,
        "attempts": llm_lora_attempts,
        "attempted_answers": list(llm_lora_attempted_answers),
        "similarity_avg": similarity_avg,
    }
    if extra_methods:
        for name, payload in extra_methods.items():
            if payload:
                methods[name] = dict(payload)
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
    rag_answer: Optional[LLMAnswer],
    rag_attempts: int,
    rag_score: float,
    similarity_avg: Optional[float],
    baseline_prompt: str,
    baseline_llm_answer: Optional[LLMAnswer],
    baseline_attempts: int,
    gemini_baseline_attempts: int,
) -> Dict[str, Any]:
    methods_jsonl = {
        name: {
            k: v
            for k, v in payload.items()
            if k not in {"prompt", "attempted_answers", "answer", "trace"}  # keep JSONL lean
        }
        for name, payload in methods.items()
    }

    attempts = {
        "baseline": baseline_attempts,
        "gemini_baseline": gemini_baseline_attempts,
        "rag": rag_attempts,
        "lora": lora_attempts,
    }
    agent_attempts = methods.get("llm_agent", {}).get("attempts")
    if agent_attempts is not None:
        attempts["agent"] = agent_attempts

    jsonl_record = {
        "timestamp": utcnow_iso(),
        "user_id": task.user.id,
        "bet_id": task.bet.id,
        "contract_id": task.contract.id,
        "round_for_user": task.round_for_user,
        "round_global": task.round_global,
        "ground_truth": ground_truth.answer_text,
        "attempts": attempts,
        "similarity_avg": similarity_avg,
        "methods": methods_jsonl,
    }

    prompts = {
        "baseline": baseline_prompt,
        "gemini_baseline": baseline_prompt,
        "rag": lora_prompt,
        "lora": lora_prompt,
    }
    agent_prompt = methods.get("llm_agent", {}).get("prompt")
    if agent_prompt:
        prompts["agent"] = agent_prompt

    scores = {
        "baseline": methods_jsonl.get("llm_baseline", {}).get("score"),
        "gemini_baseline": methods_jsonl.get("gemini_baseline", {}).get("score"),
        "rag": rag_score,
        "lora": lora_score,
        "random": methods_jsonl.get("random_baseline", {}).get("score"),
    }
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
    "is_supported_contract",
    "compute_random_ground_truth",
    "fetch_strong_users",
    "fetch_strongest_users",
    "fetch_user_bets",
]
