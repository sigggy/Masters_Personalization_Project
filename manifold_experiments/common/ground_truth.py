"""Baseline ground-truth generators for experimentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set

from manifold_common.models.context_m import UserGroundTruth


@dataclass(frozen=True)
class RandomGroundTruthStats:
    """Summary of the expected accuracy for a random guess."""

    choice_count: int
    matching_choices: int
    expected_accuracy: float


class RandomGroundTruth:
    """Helper that computes expected accuracy for a random guess baseline."""

    def expected_accuracy(
        self,
        answer_choices: Sequence[str],
        ground_truth: UserGroundTruth,
    ) -> Optional[RandomGroundTruthStats]:
        """Return the probability that a uniform random guess is correct."""

        normalized = self._normalize(answer_choices)
        if not normalized:
            return None

        truth = (ground_truth.answer_text or "").strip().upper()
        if not truth:
            return None

        matching = sum(1 for choice in normalized if choice == truth)
        probability = matching / len(normalized)
        return RandomGroundTruthStats(
            choice_count=len(normalized),
            matching_choices=matching,
            expected_accuracy=probability,
        )

    def _normalize(self, answer_choices: Sequence[str]) -> List[str]:
        normalized: List[str] = []
        seen: Set[str] = set()
        for choice in answer_choices:
            text = (choice or "").strip()
            if not text:
                continue
            canonical = text.upper()
            if canonical in seen:
                continue
            seen.add(canonical)
            normalized.append(canonical)
        return normalized


__all__ = ["RandomGroundTruth", "RandomGroundTruthStats"]
