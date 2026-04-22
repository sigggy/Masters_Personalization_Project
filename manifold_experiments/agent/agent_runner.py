from __future__ import annotations

from datetime import datetime
import logging
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Protocol

from pydantic import BaseModel, ConfigDict

from .llm_client import AgentLLMClient, StubLLMClient
from .models import (
    AgentAction,
    AgentContext,
    AgentRequest,
    AgentResult,
    ToolCall,
    ToolCallValidation,
    ToolResult,
    ToolSpec,
)
from .prompt import CONTEXT_PLACEHOLDER, FINAL_TOOL_NAME


class AgentConfig(BaseModel):
    """Configuration knobs for the agent runner.

    Keep this as the single source of truth for agent behavior defaults.
    """

    model_config = ConfigDict(frozen=True)

    # Max number of exploration steps before forcing final prediction.
    max_steps: int = 4
    max_tool_calls: int = 2
    max_context_chars: int = 8000


def continue_explore(
    exploration_step: int,
    current_budget: int,
    *,
    max_steps: int,
    max_tool_calls: int,
) -> bool:
    """Return True if we should keep exploring, False to force final answer."""
    if exploration_step >= max_steps:
        return False
    if current_budget >= max_tool_calls:
        return False
    return True


class ToolAPIClient(Protocol):
    def call(self, tool_call: ToolCall) -> ToolResult:
        ...


class StubToolClient:
    """Placeholder tool API client; echoes validated inputs."""

    def call(self, tool_call: ToolCall) -> ToolResult:
        payload = {
            "tool": tool_call.name,
            "params": dict(tool_call.arguments),
            "summary": "stubbed tool result",
        }
        return ToolResult(name=tool_call.name, ok=True, data=payload)


class ToolCallValidator:
    """Validates tool calls and enforces time gating/limits."""

    def __init__(self) -> None:
        self._user_scoped_tools = {
            "list_user_bets_recent",
            "get_user_bet_stats",
            "search_user_bet_embeddings",
        }
        self._specs: Dict[str, ToolSpec] = {
            "list_user_bets_recent": ToolSpec(
                name="list_user_bets_recent",
                required=set(),
                optional={"limit"},
                max_limits={"limit": 15},
            ),
            "get_user_bet_stats": ToolSpec(
                name="get_user_bet_stats",
                required=set(),
                optional=set(),
                max_limits={},
            ),
            "search_user_bet_embeddings": ToolSpec(
                name="search_user_bet_embeddings",
                required={"query_text"},
                optional={"top_k", "filters"},
                max_limits={"top_k": 15},
            ),
            "search_contract_comment_embeddings": ToolSpec(
                name="search_contract_comment_embeddings",
                required={"contract_id", "query_text"},
                optional={"top_k"},
                max_limits={"top_k": 15},
            ),
        }

    def validate(
        self,
        tool_call: ToolCall,
        *,
        as_of_time: datetime,
        current_user_id: str,
    ) -> ToolCallValidation:
        spec = self._specs.get(tool_call.name)
        if spec is None:
            return ToolCallValidation(ok=False, error=f"Unknown tool: {tool_call.name}")

        args = dict(tool_call.arguments or {})
        normalized_user_id = str(current_user_id or "").strip()
        if tool_call.name in self._user_scoped_tools and not normalized_user_id:
            return ToolCallValidation(
                ok=False,
                error="Current user_id is unavailable in request metadata.",
            )

        warnings: List[str] = []
        deprecated_args: Dict[str, set[str]] = {
            "list_user_bets_recent": {"lookback_days"},
            "get_user_bet_stats": {"window_days"},
            "search_contract_comment_embeddings": {"lookback_days"},
        }
        for key in deprecated_args.get(tool_call.name, set()):
            if key in args:
                args.pop(key, None)
                warnings.append(f"{key}_ignored")

        if tool_call.name in self._user_scoped_tools:
            if "user_id" in args:
                warnings.append("user_id_overridden")
            args["user_id"] = normalized_user_id

        missing = spec.required - set(args.keys())
        if missing:
            missing_sorted = ", ".join(sorted(missing))
            return ToolCallValidation(ok=False, error=f"Missing required args: {missing_sorted}")

        if tool_call.name == "search_user_bet_embeddings":
            filters = args.get("filters")
            if isinstance(filters, dict) and "lookback_days" in filters:
                cleaned_filters = dict(filters)
                cleaned_filters.pop("lookback_days", None)
                args["filters"] = cleaned_filters
                warnings.append("filters.lookback_days_ignored")

        for key, max_value in spec.max_limits.items():
            if key in args:
                try:
                    numeric = int(args[key])
                except (TypeError, ValueError):
                    numeric = max_value
                    warnings.append(f"{key}_coerced")
                if numeric > max_value:
                    numeric = max_value
                    warnings.append(f"{key}_clamped")
                args[key] = numeric

        if "as_of_time" in args or "before_time" in args or "after_time" in args:
            warnings.append("time_gate_overridden")
        args.pop("as_of_time", None)
        args.pop("before_time", None)
        args.pop("after_time", None)
        args["as_of_time"] = as_of_time.isoformat()

        return ToolCallValidation(
            ok=True,
            call=ToolCall(name=tool_call.name, arguments=args),
            warnings=warnings,
        )


class AgentRunner:
    """High-level agent loop with stubbed LLM + tool calls."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        llm_client: AgentLLMClient,
        tool_client: ToolAPIClient,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config
        self._llm = llm_client
        self._tools = tool_client
        self._validator = ToolCallValidator()
        self._logger = logger or logging.getLogger(__name__)

    @classmethod
    def build_stub(
        cls,
        config: Optional[AgentConfig] = None,
        *,
        logger: Optional[logging.Logger] = None,
    ) -> "AgentRunner":
        return cls(
            config or AgentConfig(),
            llm_client=StubLLMClient(),
            tool_client=StubToolClient(),
            logger=logger,
        )

    def run(self, request: AgentRequest) -> AgentResult:
        if not request.answer_choices:
            raise ValueError("AgentRequest.answer_choices must contain at least one value.")
        current_user_id = self._resolve_current_user_id(request.metadata)
        run_started_at = time.perf_counter()

        context = AgentContext(
            prompt=request.prompt,
            answer_choices=list(request.answer_choices),
        )

        trace_steps: List[Dict[str, Any]] = []
        tool_calls: List[Dict[str, Any]] = []
        attempted_answers: List[str] = []
        attempts = 0
        final_answer: Optional[str] = None
        stop_reason = "max_steps"
        llm_elapsed_seconds_total = 0.0
        tool_elapsed_seconds_total = 0.0
        tool_cycle_elapsed_seconds_total = 0.0

        exploration_template = request.prompt
        final_template = request.final_prompt

        for step_idx in range(self.config.max_steps):
            context.steps_run += 1
            exploration_step = step_idx + 1
            if not continue_explore(
                exploration_step,
                context.tool_calls_made,
                max_steps=self.config.max_steps,
                max_tool_calls=self.config.max_tool_calls,
            ):
                prompt_text = self._render_prompt(final_template, context)
                step_request = self._with_prompt(request, prompt_text)
                llm_step_started_at = time.perf_counter()
                action = self._llm.final_answer(request=step_request, context=context)
                llm_elapsed_seconds = max(0.0, time.perf_counter() - llm_step_started_at)
                llm_elapsed_seconds_total += llm_elapsed_seconds
                attempts += 1
                if action.kind == "tool_call" and self._is_final_tool(action.tool_name):
                    tool_answer = self._extract_tool_answer(action.tool_args)
                    final_answer, answer_empty = self._coerce_answer(
                        tool_answer, step_request.answer_choices
                    )
                    stop_reason = "forced_final_tool_call"
                    if answer_empty:
                        self._logger.warning(
                            "Agent returned empty final answer (forced). Using UNKNOWN."
                        )
                else:
                    final_answer = "UNKNOWN"
                    answer_empty = True
                    stop_reason = "forced_final_missing_tool_call"
                    self._logger.warning(
                        "Agent did not return submit_prediction tool call when forced. Using UNKNOWN."
                    )
                attempted_answers.append(final_answer)
                trace_steps.append(
                    {
                        "step": step_idx + 1,
                        "action": "final",
                        "answer": final_answer,
                        "answer_in_choices": final_answer in step_request.answer_choices,
                        "answer_empty": answer_empty,
                        "raw_response": action.raw,
                        "prompt": prompt_text,
                        "forced_final": True,
                        "final_tool_call": action.kind == "tool_call"
                        and self._is_final_tool(action.tool_name),
                        "final_tool_name": action.tool_name,
                        "token_usage": self._trace_token_usage(action),
                        "llm_elapsed_seconds": llm_elapsed_seconds,
                    }
                )
                break

            prompt_text = self._render_prompt(exploration_template, context)
            step_request = self._with_prompt(request, prompt_text)
            llm_step_started_at = time.perf_counter()
            action = self._llm.next_action(request=step_request, context=context)
            llm_elapsed_seconds = max(0.0, time.perf_counter() - llm_step_started_at)
            llm_elapsed_seconds_total += llm_elapsed_seconds
            attempts += 1

            if action.kind == "tool_call":
                tool_name = action.tool_name or ""
                tool_args = action.tool_args or {}
                if self._is_final_tool(tool_name):
                    final_answer, answer_empty = self._coerce_answer(
                        self._extract_tool_answer(tool_args), step_request.answer_choices
                    )
                    if answer_empty:
                        self._logger.warning(
                            "Agent returned empty final answer via tool call. Using UNKNOWN."
                        )
                    attempted_answers.append(final_answer)
                    trace_steps.append(
                        {
                            "step": step_idx + 1,
                            "action": "final",
                            "answer": final_answer,
                            "answer_in_choices": final_answer in step_request.answer_choices,
                            "answer_empty": answer_empty,
                            "raw_response": action.raw,
                            "prompt": prompt_text,
                            "final_tool_call": True,
                            "final_tool_name": action.tool_name,
                            "token_usage": self._trace_token_usage(action),
                            "llm_elapsed_seconds": llm_elapsed_seconds,
                        }
                    )
                    stop_reason = "final_tool_call"
                    break
                validation = self._validator.validate(
                    ToolCall(name=tool_name, arguments=dict(tool_args)),
                    as_of_time=step_request.as_of_time,
                    current_user_id=current_user_id,
                )
                if not validation.ok or validation.call is None:
                    trace_steps.append(
                        {
                            "step": step_idx + 1,
                            "action": "tool_call",
                            "tool_name": tool_name,
                            "tool_args": tool_args,
                            "error": validation.error or "invalid_tool_call",
                            "raw_response": action.raw,
                            "prompt": prompt_text,
                            "token_usage": self._trace_token_usage(action),
                            "llm_elapsed_seconds": llm_elapsed_seconds,
                        }
                    )
                    self._append_context(context, "tool_error", validation.error or "invalid_tool_call")
                    continue

                context.tool_calls_made += 1
                tool_step_started_at = time.perf_counter()
                result = self._tools.call(validation.call)
                tool_elapsed_seconds = max(0.0, time.perf_counter() - tool_step_started_at)
                tool_elapsed_seconds_total += tool_elapsed_seconds
                tool_cycle_elapsed_seconds = llm_elapsed_seconds + tool_elapsed_seconds
                tool_cycle_elapsed_seconds_total += tool_cycle_elapsed_seconds

                tool_call_entry = {
                    "name": validation.call.name,
                    "args": dict(validation.call.arguments),
                    "ok": result.ok,
                }
                if validation.warnings:
                    tool_call_entry["warnings"] = list(validation.warnings)
                tool_calls.append(tool_call_entry)

                trace_steps.append(
                    {
                        "step": step_idx + 1,
                        "action": "tool_call",
                        "tool_name": validation.call.name,
                        "tool_args": dict(validation.call.arguments),
                        "tool_result": result.data if result.ok else None,
                        "error": result.error if not result.ok else None,
                        "warnings": list(validation.warnings),
                        "raw_response": action.raw,
                        "prompt": prompt_text,
                        "token_usage": self._trace_token_usage(action),
                        "llm_elapsed_seconds": llm_elapsed_seconds,
                        "tool_elapsed_seconds": tool_elapsed_seconds,
                        "tool_cycle_elapsed_seconds": tool_cycle_elapsed_seconds,
                    }
                )
                self._append_context(context, "tool_result", str(result.data))
                continue

            if action.kind == "final":
                self._logger.warning(
                    "Agent returned final answer without submit_prediction tool call. Continuing."
                )
                trace_steps.append(
                    {
                        "step": step_idx + 1,
                        "action": "final",
                        "answer": action.answer,
                        "answer_in_choices": False,
                        "answer_empty": action.answer is None or not str(action.answer).strip(),
                        "raw_response": action.raw,
                        "prompt": prompt_text,
                        "final_tool_call": False,
                        "final_tool_name": action.tool_name,
                        "error": "missing_final_tool_call",
                        "token_usage": self._trace_token_usage(action),
                        "llm_elapsed_seconds": llm_elapsed_seconds,
                    }
                )
                self._append_context(context, "tool_error", "missing_final_tool_call")
                continue

        if final_answer is None:
            raise RuntimeError("Agent failed to produce a final answer before budget exhaustion.")

        trace = {
            "steps": trace_steps,
            "tool_calls": tool_calls,
            "stop_reason": stop_reason,
            "steps_run": context.steps_run,
            "tool_calls_made": context.tool_calls_made,
            "llm_elapsed_seconds_total": llm_elapsed_seconds_total,
            "tool_elapsed_seconds_total": tool_elapsed_seconds_total,
            "tool_cycle_elapsed_seconds_total": tool_cycle_elapsed_seconds_total,
            "elapsed_seconds_total": max(0.0, time.perf_counter() - run_started_at),
        }

        return AgentResult(
            answer=final_answer,
            attempts=max(attempts, 1),
            attempted_answers=attempted_answers,
            trace=trace,
        )

    def _append_context(self, context: AgentContext, label: str, content: str) -> None:
        entry = f"[{label}] {content}\n"
        combined = context.buffer + entry
        if len(combined) > self.config.max_context_chars:
            combined = combined[-self.config.max_context_chars :]
        context.buffer = combined

    @staticmethod
    def _render_prompt(template: str, context: AgentContext) -> str:
        gathered = context.buffer.strip() or "None"
        return template.replace(CONTEXT_PLACEHOLDER, gathered)

    @staticmethod
    def _with_prompt(request: AgentRequest, prompt_text: str) -> AgentRequest:
        return AgentRequest(
            prompt=prompt_text,
            final_prompt=request.final_prompt,
            answer_choices=request.answer_choices,
            as_of_time=request.as_of_time,
            metadata=request.metadata,
        )

    @staticmethod
    def _coerce_answer(
        answer: Optional[str], answer_choices: Sequence[str]
    ) -> tuple[str, bool]:
        if answer is None:
            return "UNKNOWN", True
        cleaned = str(answer).strip()
        if not cleaned:
            return "UNKNOWN", True
        if cleaned in answer_choices:
            return cleaned, False
        cleaned_upper = cleaned.upper()
        for choice in answer_choices:
            if cleaned_upper == str(choice).upper():
                return choice, False
        return cleaned, False

    @staticmethod
    def _is_final_tool(name: Optional[str]) -> bool:
        if not name:
            return False
        return str(name).strip().lower() == FINAL_TOOL_NAME.lower()

    @staticmethod
    def _extract_tool_answer(tool_args: Optional[Mapping[str, Any]]) -> Optional[str]:
        if not tool_args:
            return None
        for key in ("predicted_outcome", "answer", "choice"):
            if key in tool_args:
                return tool_args.get(key)
        return None

    @staticmethod
    def _trace_token_usage(action: AgentAction) -> Optional[Dict[str, Any]]:
        token_usage = action.token_usage
        if not isinstance(token_usage, Mapping):
            return None
        return dict(token_usage)

    @staticmethod
    def _resolve_current_user_id(metadata: Mapping[str, Any]) -> str:
        raw = metadata.get("user_id")
        user_id = str(raw or "").strip()
        if not user_id:
            raise ValueError("AgentRequest.metadata.user_id is required for user-scoped tools.")
        return user_id


__all__ = [
    "AgentAction",
    "AgentConfig",
    "AgentRequest",
    "AgentResult",
    "AgentRunner",
    "continue_explore",
    "ToolCall",
    "ToolResult",
]
