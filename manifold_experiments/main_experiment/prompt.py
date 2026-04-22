"""Utilities for constructing and validating RAG prompts for a specific user."""

from __future__ import annotations

from dataclasses import dataclass
import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from sqlalchemy.orm import Session

from manifold_common.models import ContractClean as ContractModel
from manifold_common.models import UserClean as UserModel
from manifold_experiments.common.context import (
    build_context_to_budget,
    build_rag_contract_context,
    build_rag_user_context,
    return_raw_contexts,
    get_contract_answers,
)


PROMPT_TEMPLATE = """
You are modeling a specific user on a prediction market. Your task is to predict the single outcome this user is most likely to choose on the current contract.

You must output exactly one JSON object predicting which answer choice this user would select.

Rules:
1. Use ONLY the provided user context, history context, and contract context.
2. You MUST select exactly one answer from the allowed choices.
3. Your entire output MUST be a single JSON object with ONE key.
4. Do NOT add text, explanations, Markdown, or extra keys.
5. The value MUST match exactly one of the allowed answer choices (uppercase).

Required output format (match EXACTLY):
{{"predicted_outcome": "<ONE ALLOWED CHOICE>"}}

User Context:
{user_profile_json}

Relevant User History (bets and comments):
{history_context_json}

Contract Context:
{contract_json}

Question:
{contract_question}

Allowed Answer Choices (uppercase):
{answer_choices_json}

Reminder — final output MUST be exactly:
{{"predicted_outcome": "<ONE ALLOWED CHOICE>"}}
"""


PROMPT_TEMPLATE_BASELINE = """
You are modeling a specific user on a prediction market. Your task is to predict the single outcome this user is most likely to choose on the current contract.

You must output exactly one JSON object predicting which answer choice this user would select.

Rules:
1. Use ONLY the provided user context and contract context.
2. You MUST select exactly one answer from the allowed choices.
3. Your entire output MUST be a single JSON object with ONE key.
4. Do NOT add text, explanations, Markdown, or extra keys.
5. The value MUST match exactly one of the allowed answer choices (uppercase).

Required output format (match EXACTLY):
{{"predicted_outcome": "<ONE ALLOWED CHOICE>"}}

User Context:
{user_profile_json}

Contract Context:
{contract_json}

Question:
{contract_question}

Allowed Answer Choices (uppercase):
{answer_choices_json}

Reminder — final output MUST be exactly:
{{"predicted_outcome": "<ONE ALLOWED CHOICE>"}}
"""

def _to_json(data: Any) -> str:
    """Serialize Python structures into compact JSON strings."""

    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)


@dataclass
class BuildPromptRequest:
    user: UserModel
    contract: ContractModel
    before_time: datetime
    mode: str
    top_k: int
    allowed_outcomes: Set[str]


class Prompt:
    """Build prompts and validate LLM responses."""

    def __init__(
        self,
        session: Session,
        *,
        max_comment_chars: int,
        context_token_budget: int,
    ) -> None:
        self.session = session
        self.max_comment_chars = max_comment_chars
        self.context_token_budget = context_token_budget
        self._allowed_choices: Set[str] = set()
        self._answer_choices: List[str] = []
        self._retrieved_contexts: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
            "context": {"bets_context": [], "comments_context": []}
        }

    def _build_common(
        self,
        *,
        user: UserModel,
        contract: ContractModel,
    ) -> tuple:
        user_payload = build_rag_user_context(user)
        contract_payload = build_rag_contract_context(contract)
        answer_choices = [
            answer.upper() for answer in get_contract_answers(self.session, contract.id)
        ]
        question_text = (
            contract_payload["contract_context"].get("question") or contract.question
        )

        self._answer_choices = answer_choices
        self._allowed_choices = {choice.upper() for choice in answer_choices}
        return user_payload, contract_payload, answer_choices, question_text


    @staticmethod
    def _apply_context_budget(
        *,
        raw_contexts: Dict[str, Dict[str, List[Dict[str, Any]]]],
        total_context_token_budget: int,
    ) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        context_payload = raw_contexts.get("context", {})
        bet_dicts = context_payload.get("bets_context", [])
        comment_dicts = context_payload.get("comments_context", [])
        selected_bets, selected_comments = build_context_to_budget(
            bet_dicts=bet_dicts,
            comment_dicts=comment_dicts,
            total_budget_tokens=total_context_token_budget,
        )
        return {
            "context": {
                "bets_context": selected_bets,
                "comments_context": selected_comments,
            }
        }

    def build_with_context(
        self,
        *,
        user: UserModel,
        contract: ContractModel,
        before_time: datetime,
        top_k: int,
        allowed_outcomes: Set[str],
        fallback_budget: Optional[int] = None,
    ) -> tuple[str, Optional[str]]:
        """Assemble one or two prompts for the provided user and contract."""
        user_payload, contract_payload, answer_choices, question_text = self._build_common(
            user=user, contract=contract
        )

        raw_contexts = return_raw_contexts(
            self.session,
            user=user,
            contract=contract,
            top_k=top_k,
            before_time=before_time,
            allowed_outcomes=allowed_outcomes,
            max_comment_chars=self.max_comment_chars,
        )

        primary_budget = max(1, self.context_token_budget)
        primary_contexts = self._apply_context_budget(
            raw_contexts=raw_contexts,
            total_context_token_budget=primary_budget,
        )
        self._retrieved_contexts = primary_contexts

        primary_prompt = PROMPT_TEMPLATE.format(
            user_profile_json=_to_json(user_payload["user_profile"]),
            contract_json=_to_json(contract_payload["contract_context"]),
            contract_question=question_text,
            answer_choices_json=_to_json(answer_choices),
            history_context_json=_to_json(primary_contexts),
        )

        fallback_prompt: Optional[str] = None
        if fallback_budget is not None:
            if fallback_budget < primary_budget:
                fallback_contexts = self._apply_context_budget(
                    raw_contexts=raw_contexts,
                    total_context_token_budget=fallback_budget,
                )
                fallback_prompt = PROMPT_TEMPLATE.format(
                    user_profile_json=_to_json(user_payload["user_profile"]),
                    contract_json=_to_json(contract_payload["contract_context"]),
                    contract_question=question_text,
                    answer_choices_json=_to_json(answer_choices),
                    history_context_json=_to_json(fallback_contexts),
                )

        return primary_prompt, fallback_prompt

    def build_without_context(
        self,
        *,
        user: UserModel,
        contract: ContractModel,
        before_time: datetime,
    ) -> str:
        """Assemble a prompt that omits retrieved user history."""

        user_payload, contract_payload, answer_choices, question_text = self._build_common(
            user=user, contract=contract
        )

        self._retrieved_contexts = {"context": {"bets_context": [], "comments_context": []}}

        prompt_text = PROMPT_TEMPLATE_BASELINE.format(
            user_profile_json=_to_json(user_payload["user_profile"]),
            contract_json=_to_json(contract_payload["contract_context"]),
            contract_question=question_text,
            answer_choices_json=_to_json(answer_choices),
        )
        return prompt_text

    def build(self, request: BuildPromptRequest) -> str:
        mode = (request.mode or "").strip().lower()
        if mode == "rag":
            if request.top_k is None:
                raise ValueError("top_k must be provided for RAG mode.")
            prompt_text, _ = self.build_with_context(
                user=request.user,
                contract=request.contract,
                before_time=request.before_time,
                top_k=request.top_k,
                allowed_outcomes=request.allowed_outcomes,
            )
            return prompt_text
        if mode == "default":
            return self.build_without_context(
                user=request.user,
                contract=request.contract,
                before_time=request.before_time,
            )
        raise ValueError("Unsupported prompt build mode; expected 'rag' or 'default'.")

    def answer_choices(self) -> List[str]:
        """Return the answer choices from the last ``build`` call."""

        return list(self._answer_choices)

    def retrieved_contexts(self) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """Return the nested context payload gathered during the last ``build`` call."""

        return self._retrieved_contexts
