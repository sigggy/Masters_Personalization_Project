"""Helpers for deciding whether a user's results should be committed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional


def _coerce_nonnegative_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def validate_min_successful_round_fraction(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "min_successful_round_fraction_for_commit must be a float between 0.0 and 1.0."
        ) from exc
    if parsed < 0.0 or parsed > 1.0:
        raise ValueError(
            "min_successful_round_fraction_for_commit must be between 0.0 and 1.0."
        )
    return parsed


@dataclass(frozen=True)
class UserCommitDecision:
    successful_rounds: int
    failed_rounds: int
    min_successful_round_fraction_for_commit: float

    @classmethod
    def from_metrics(
        cls,
        metrics: Mapping[str, Any],
        *,
        min_successful_round_fraction_for_commit: float,
    ) -> "UserCommitDecision":
        return cls(
            successful_rounds=_coerce_nonnegative_int(metrics.get("rounds", 0)),
            failed_rounds=_coerce_nonnegative_int(metrics.get("failed_rounds", 0)),
            min_successful_round_fraction_for_commit=validate_min_successful_round_fraction(
                min_successful_round_fraction_for_commit
            ),
        )

    @property
    def total_attempted_rounds(self) -> int:
        return self.successful_rounds + self.failed_rounds

    @property
    def successful_round_fraction(self) -> Optional[float]:
        if self.total_attempted_rounds <= 0:
            return None
        return self.successful_rounds / self.total_attempted_rounds

    @property
    def has_attempted_rounds(self) -> bool:
        return self.total_attempted_rounds > 0

    @property
    def should_commit(self) -> bool:
        fraction = self.successful_round_fraction
        return fraction is not None and fraction > self.min_successful_round_fraction_for_commit

    def rejection_payload(self) -> Dict[str, Any]:
        return {
            "error_type": "InsufficientSuccessfulRoundFraction",
            "reason": (
                f"successful_round_fraction {self.successful_round_fraction:.3f} must be greater "
                f"than {self.min_successful_round_fraction_for_commit:.3f}"
                if self.successful_round_fraction is not None
                else "No attempted rounds were available to commit."
            ),
            "successful_rounds": self.successful_rounds,
            "failed_rounds": self.failed_rounds,
            "total_attempted_rounds": self.total_attempted_rounds,
            "successful_round_fraction": self.successful_round_fraction,
            "min_successful_round_fraction_for_commit": (
                self.min_successful_round_fraction_for_commit
            ),
        }


__all__ = ["UserCommitDecision", "validate_min_successful_round_fraction"]
