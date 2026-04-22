"""Agent prompt construction."""

from __future__ import annotations

import json
from typing import Any, List, Mapping, Optional, Sequence

from sqlalchemy.orm import Session
from manifold_common.models import ContractClean as ContractModel
from manifold_common.models import UserClean as UserModel
from manifold_experiments.common.context import (
    build_rag_contract_context,
    build_rag_user_context,
    get_contract_answers,
)

from pydantic import BaseModel, ConfigDict


CONTEXT_PLACEHOLDER = "<<CONTEXT_SO_FAR>>"
FINAL_TOOL_NAME = "submit_prediction"

TOOL_LIST = """\
- list_user_bets_recent(limit<=15)  # current user only
- get_user_bet_stats()  # current user only
- search_user_bet_embeddings(query_text, top_k<=15, filters? contract_id only)  # current user only
- search_contract_comment_embeddings(contract_id, query_text, top_k<=15)
- submit_prediction(predicted_outcome)  # Use only when ready to answer.
"""

TOOL_CALL_FORMAT = """
Tool call format (exact JSON):
{"tool_call": {"name": "<TOOL_NAME>", "arguments": "<JSON STRING>"}}
""".strip()

PROMPT_TEMPLATE_EXPLORE = """
You are an agent that predicts which outcome a specific user would choose on this contract.

You may request tool calls to gather more context. Use ONLY the tools listed below.
Time gating is handled internally; do not provide absolute timestamps.
Recency should be controlled only by limit/top_k, not by time-window parameters.
When you are ready to answer, call `{final_tool}` with the predicted outcome.

Available Tools:
{tool_list}

{tool_call_format}

User Context:
{user_profile_json}

Contract Context:
{contract_json}

Question:
{contract_question}

Allowed Answer Choices (uppercase):
{answer_choices_json}

Compacted User Memory (Bets):
{compacted_bets_memory}

Compacted User Memory (Comments):
{compacted_comments_memory}

Context Gathered So Far:
{context_placeholder}
""".strip()

PROMPT_TEMPLATE_FINAL = """
You are an agent that predicts which outcome a specific user would choose on this contract.

You must answer by calling `{final_tool}`. No other tool calls are allowed.

User Context:
{user_profile_json}

Contract Context:
{contract_json}

Question:
{contract_question}

Allowed Answer Choices (uppercase):
{answer_choices_json}

Compacted User Memory (Bets):
{compacted_bets_memory}

Compacted User Memory (Comments):
{compacted_comments_memory}

Context Gathered So Far:
{context_placeholder}

Return ONLY this JSON (exact format):
{{"tool_call": {{"name": "{final_tool}", "arguments": "{{\\\"predicted_outcome\\\": \\\"<ONE ALLOWED CHOICE>\\\"}}"}}}}
""".strip()


class BuildAgentPromptRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    user: UserModel
    contract: ContractModel
    answer_choices: Optional[Sequence[str]] = None
    compacted_bets_memory: Optional[str] = None
    compacted_comments_memory: Optional[str] = None


def _to_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)


def _memory_block(value: Optional[str]) -> str:
    text = (value or "").strip()
    return text if text else "None"


class AgentPrompt:
    """Builds prompts for the agent LLM loop."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self._answer_choices: List[str] = []

    def _build_common(
        self,
        *,
        user: UserModel,
        contract: ContractModel,
        answer_choices_override: Optional[Sequence[str]] = None,
    ) -> tuple[Mapping[str, Any], Mapping[str, Any], List[str], str]:
        user_payload = build_rag_user_context(user)
        contract_payload = build_rag_contract_context(contract)
        if answer_choices_override is not None:
            answer_choices = [choice.upper() for choice in answer_choices_override]
        else:
            answer_choices = [
                answer.upper() for answer in get_contract_answers(self.session, contract.id)
            ]
        question_text = (
            contract_payload["contract_context"].get("question") or contract.question
        )
        self._answer_choices = answer_choices
        return user_payload, contract_payload, answer_choices, question_text

    def build_prompts(self, request: BuildAgentPromptRequest) -> tuple[str, str, List[str]]:
        user_payload, contract_payload, answer_choices, question_text = self._build_common(
            user=request.user,
            contract=request.contract,
            answer_choices_override=request.answer_choices,
        )
        prompt_args = {
            "user_profile_json": _to_json(user_payload["user_profile"]),
            "contract_json": _to_json(contract_payload["contract_context"]),
            "contract_question": question_text,
            "answer_choices_json": _to_json(answer_choices),
            "compacted_bets_memory": _memory_block(request.compacted_bets_memory),
            "compacted_comments_memory": _memory_block(request.compacted_comments_memory),
            "context_placeholder": CONTEXT_PLACEHOLDER,
            "tool_list": TOOL_LIST,
            "tool_call_format": TOOL_CALL_FORMAT,
            "final_tool": FINAL_TOOL_NAME,
        }
        exploration_prompt = PROMPT_TEMPLATE_EXPLORE.format(**prompt_args)
        final_prompt = PROMPT_TEMPLATE_FINAL.format(**prompt_args)
        return exploration_prompt, final_prompt, list(answer_choices)


__all__ = [
    "AgentPrompt",
    "BuildAgentPromptRequest",
    "CONTEXT_PLACEHOLDER",
]
