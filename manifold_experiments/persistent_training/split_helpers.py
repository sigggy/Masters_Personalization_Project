from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy.orm import Session

from manifold_common.models import (
    BetClean as BetModel,
    ContractClean as ContractModel,
    UserClean as UserModel,
)
from manifold_common.models.context_m import UserGroundTruth
from manifold_experiments.common.context import (
    ContextLookupError,
    get_bet_context,
    get_contract_context,
    get_user_ground_truth,
)
from manifold_experiments.main_experiment.experiment_helpers import (
    fetch_user_bets,
    is_supported_contract,
)
from manifold_experiments.main_experiment.prompt import Prompt

from .artifact_store import PersistentArtifactStore


def _utcnow_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass(frozen=True)
class SplitPlan:
    train_examples: Tuple[Tuple[BetModel, ContractModel], ...]
    val_examples: Tuple[Tuple[BetModel, ContractModel], ...]
    test_examples: Tuple[Tuple[BetModel, ContractModel], ...]

    def to_json_payload(self) -> dict[str, Any]:
        return {
            "train_ids": [bet.id for bet, _ in self.train_examples],
            "val_ids": [bet.id for bet, _ in self.val_examples],
            "test_ids": [bet.id for bet, _ in self.test_examples],
            "counts": {
                "train": len(self.train_examples),
                "val": len(self.val_examples),
                "test": len(self.test_examples),
                "total": len(self.train_examples)
                + len(self.val_examples)
                + len(self.test_examples),
            },
            "generated_at": _utcnow_iso(),
        }


@dataclass(frozen=True)
class ValidationExample:
    bet_id: str
    prompt: str
    answer_choices: Tuple[str, ...]
    ground_truth: UserGroundTruth


def get_or_create_split_plan(
    *,
    session: Session,
    user_id: str,
    artifacts: PersistentArtifactStore,
    max_bets_per_user: Optional[int],
    train_split_ratio: float,
    val_split_ratio: float,
    allowed_outcomes: Set[str],
) -> SplitPlan:
    existing = artifacts.read_user_splits(user_id)
    if existing is not None:
        return _split_plan_from_payload(session, user_id=user_id, payload=existing)

    split_plan = _build_split_plan(
        session,
        user_id=user_id,
        max_bets_per_user=max_bets_per_user,
        train_split_ratio=train_split_ratio,
        val_split_ratio=val_split_ratio,
        allowed_outcomes=allowed_outcomes,
    )
    artifacts.write_user_splits(user_id, split_plan.to_json_payload())
    return split_plan


def build_validation_examples(
    *,
    session: Session,
    user: UserModel,
    split_plan: SplitPlan,
    max_comment_chars: int,
    total_context_token_budget: int,
    top_k_contexts: int,
    allowed_outcomes: Set[str],
    fallback_budget: Optional[int],
) -> Tuple[ValidationExample, ...]:
    payloads: list[ValidationExample] = []
    for bet, contract in split_plan.val_examples:
        prompt_builder = Prompt(
            session,
            max_comment_chars=max_comment_chars,
            context_token_budget=total_context_token_budget,
        )
        prompt, _ = prompt_builder.build_with_context(
            user=user,
            contract=contract,
            before_time=bet.created_time,
            top_k=top_k_contexts,
            allowed_outcomes=allowed_outcomes,
            fallback_budget=fallback_budget,
        )
        answer_choices = tuple(
            sorted(prompt_builder.answer_choices(), key=lambda value: value.upper())
        )
        ground_truth, _, _ = get_user_ground_truth(session, bet.id)
        payloads.append(
            ValidationExample(
                bet_id=bet.id,
                prompt=prompt,
                answer_choices=answer_choices,
                ground_truth=ground_truth,
            )
        )
    return tuple(payloads)


def _split_plan_from_payload(
    session: Session,
    *,
    user_id: str,
    payload: Mapping[str, Any],
) -> SplitPlan:
    train_ids = [str(value) for value in payload.get("train_ids", [])]
    val_ids = [str(value) for value in payload.get("val_ids", [])]
    test_ids = [str(value) for value in payload.get("test_ids", [])]
    return SplitPlan(
        train_examples=_load_examples_from_ids(session, user_id=user_id, bet_ids=train_ids),
        val_examples=_load_examples_from_ids(session, user_id=user_id, bet_ids=val_ids),
        test_examples=_load_examples_from_ids(session, user_id=user_id, bet_ids=test_ids),
    )


def _load_examples_from_ids(
    session: Session,
    *,
    user_id: str,
    bet_ids: Sequence[str],
) -> Tuple[Tuple[BetModel, ContractModel], ...]:
    loaded: list[Tuple[BetModel, ContractModel]] = []
    for bet_id in bet_ids:
        bet, _ = get_bet_context(session, bet_id)
        if bet.user_id != user_id:
            raise RuntimeError(
                f"Split payload mismatch: bet {bet_id} belongs to user {bet.user_id}, expected {user_id}."
            )
        contract = get_contract_context(session, bet.contract_id)
        loaded.append((bet, contract))
    return tuple(loaded)


def _build_split_plan(
    session: Session,
    *,
    user_id: str,
    max_bets_per_user: Optional[int],
    train_split_ratio: float,
    val_split_ratio: float,
    allowed_outcomes: Set[str],
) -> SplitPlan:
    bets = fetch_user_bets(session, user_id, max_bets_per_user)
    eligible: list[Tuple[BetModel, ContractModel]] = []
    for bet in bets:
        try:
            contract = get_contract_context(session, bet.contract_id)
        except ContextLookupError:
            continue
        if not is_supported_contract(contract, allowed_outcomes):
            continue
        eligible.append((bet, contract))

    eligible.sort(key=lambda pair: (pair[0].created_time, pair[0].id))
    total = len(eligible)
    if total <= 0:
        raise RuntimeError(f"No eligible bets found for user '{user_id}'.")
    train_count = int(total * train_split_ratio)
    val_count = int(total * val_split_ratio)
    train_end = max(0, min(train_count, total))
    val_end = max(train_end, min(train_end + val_count, total))
    train_examples = tuple(eligible[:train_end])
    val_examples = tuple(eligible[train_end:val_end])
    test_examples = tuple(eligible[val_end:])
    return SplitPlan(
        train_examples=train_examples,
        val_examples=val_examples,
        test_examples=test_examples,
    )


__all__ = [
    "SplitPlan",
    "ValidationExample",
    "build_validation_examples",
    "get_or_create_split_plan",
]
