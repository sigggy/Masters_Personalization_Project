"""Shared Pydantic models describing experiment context payloads."""

from __future__ import annotations

from typing import List, Optional, TYPE_CHECKING

from pydantic import BaseModel, Field, field_validator

if TYPE_CHECKING:  # pragma: no cover - only for type checking
    from .contract_m import ContractClean as ContractModel
    from .users_m import UserClean as UserModel


class UserContext(BaseModel):
    """Compact profile details surfaced to language models."""

    username: str
    bio: Optional[str] = None
    balance: Optional[float] = None
    total_profit: Optional[float] = None
    total_volume: Optional[float] = None
    follower_count: Optional[int] = None

    @classmethod
    def from_model(cls, user: "UserModel") -> "UserContext":
        return cls(
            username=user.username,
            bio=user.bio,
            balance=float(user.balance) if user.balance is not None else None,
            total_profit=float(user.total_profit) if user.total_profit is not None else None,
            total_volume=float(user.total_volume) if user.total_volume is not None else None,
            follower_count=user.follower_count,
        )


class ContractContext(BaseModel):
    """Minimal contract metadata used for retrieval-augmented prompts."""

    question: str
    description: Optional[str] = None
    outcome_type: Optional[str] = None
    mechanism: Optional[str] = None
    volume: float
    unique_bettor_count: int
    group_slugs: List[str] = Field(default_factory=list)

    @classmethod
    def from_model(cls, contract: "ContractModel") -> "ContractContext":
        return cls(
            question=contract.question,
            description=contract.description_raw,
            outcome_type=contract.outcome_type,
            mechanism=contract.mechanism,
            volume=float(contract.volume),
            unique_bettor_count=contract.unique_bettor_count,
            group_slugs=list(contract.group_slugs or []),
        )


class BetRAGContext(BaseModel):
    """Bet-specific context describing a user's historical decision."""

    contract_question: str
    user_decision: str
    bet_amount: Optional[float] = None
    answer_text: Optional[str] = None
    user_comment_texts: List[str] = Field(default_factory=list)
    similarity: Optional[float] = None


class CommentRAGContext(BaseModel):
    """Comment-specific context describing a user's historical writing."""

    contract_question: str
    comment_text: str
    comment_created_time: Optional[str] = None
    similarity: Optional[float] = None


class UserGroundTruth(BaseModel):
    """Ground truth annotation capturing the user's chosen answer."""

    answer_text: str
    @field_validator("answer_text")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


class LLMAnswer(BaseModel):
    """Model capturing the LLM's predicted answer choice."""

    answer_text: str
    @field_validator("answer_text")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


__all__ = [
    "BetRAGContext",
    "CommentRAGContext",
    "ContractContext",
    "UserContext",
    "UserGroundTruth",
    "LLMAnswer",
]
