"""Scoring helpers for experiment evaluation."""

from __future__ import annotations

from typing import Optional

from manifold_common.models.context_m import LLMAnswer, UserGroundTruth


def exact_match_accuracy(
    ground_truth: UserGroundTruth,
    llm_answer: Optional[LLMAnswer],
) -> int:
    """
    Return 1 when the LLM prediction matches the ground truth answer, else 0.

    The output is purposely discrete for now but is expected to evolve into a
    continuous score between 0 and 1 as evaluation needs grow.
    """

    if llm_answer is None or not llm_answer.answer_text:
        return 0
    return int(llm_answer.answer_text == ground_truth.answer_text)
