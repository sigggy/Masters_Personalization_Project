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
    build_rag_contract_context,
    build_rag_user_context,
    return_contexts,
    get_contract_answers,
)


PROMPT_TEMPLATE = """You are modeling a specific user on a prediction market. Your task is to predict the single outcome this user is most likely to choose on the current contract. Use the provided context only. Do not invent answers beyond the allowed choices. Make your reasoning user-specific, highlight any uncertainty, and end with a structured JSON object exactly matching the requested schema.

User context:
{user_profile_json}

Relevant user history context (bets and comments):
{history_context_json}

Contract context payload:
{contract_json}

Here is the question we are answering for the user:
{contract_question}

Here are the possible answer choices (uppercase). You must predict one of them:
{answer_choices_json}

Remember you must choose a predicted outcome that matches a answer choice exactly.
The predicted outcome represents your model of what the user would pick in this situation. 
Final response requirements (JSON only):
{{
  "predicted_outcome": "...",
}}
"""
PROMPT_TEMPLATE_BASELINE = """You are modeling a specific user on a prediction market. Your task is to predict the single outcome this user is most likely to choose on the current contract. Use the provided context only. Do not invent answers beyond the allowed choices. Make your reasoning user-specific, highlight any uncertainty, and end with a structured JSON object exactly matching the requested schema.

User context:
{user_profile_json}

Contract context payload:
{contract_json}

Here is the question we are answering for the user:
{contract_question}

Here are the possible answer choices (uppercase). You must predict one of them:
{answer_choices_json}

Remember you must choose a predicted outcome that matches a answer choice exactly.
The predicted outcome represents your model of what the user would pick in this situation. 
Final response requirements (JSON only):
{{
  "predicted_outcome": "...",
  "rationale": "..."
}}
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


class Prompt:
    """Build prompts and validate LLM responses."""

    def __init__(self, session: Session) -> None:
        self.session = session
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

    def build_with_context(
        self,
        *,
        user: UserModel,
        contract: ContractModel,
        before_time: datetime,
        top_k: int,
    ) -> str:
        """Assemble a prompt for the provided user and contract."""

        user_payload, contract_payload, answer_choices, question_text = self._build_common(
            user=user, contract=contract
        )

        history_context_payload = return_contexts(
            self.session,
            user=user,
            contract=contract,
            top_k=top_k,
            before_time=before_time,
        )
        self._retrieved_contexts = history_context_payload

        prompt_text = PROMPT_TEMPLATE.format(
            user_profile_json=_to_json(user_payload["user_profile"]),
            contract_json=_to_json(contract_payload["contract_context"]),
            contract_question=question_text,
            answer_choices_json=_to_json(answer_choices),
            history_context_json=_to_json(history_context_payload),
        )

        return prompt_text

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
            return self.build_with_context(
                user=request.user,
                contract=request.contract,
                before_time=request.before_time,
                top_k=request.top_k,
            )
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

    def verify(self, response_text: str) -> Optional[str]:
        """Return the normalized outcome when valid JSON is provided, else None."""

        if not response_text or not response_text.strip():
            return None

        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError:
            return None

        if not isinstance(payload, dict):
            return None

        predicted_outcome = payload.get("predicted_outcome")
        rationale = payload.get("rationale")

        if not isinstance(predicted_outcome, str) or not predicted_outcome.strip():
            return None

        if rationale is None or not isinstance(rationale, str):
            return None

        normalized_outcome = predicted_outcome.strip().upper()
        return normalized_outcome if normalized_outcome in self._allowed_choices else None
