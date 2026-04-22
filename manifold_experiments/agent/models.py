from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentRequest(BaseModel):
    """Input bundle for one agent run."""

    model_config = ConfigDict(frozen=True)

    prompt: str
    final_prompt: str
    answer_choices: Sequence[str]
    as_of_time: datetime
    metadata: Mapping[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    name: str
    ok: bool
    data: Any
    error: Optional[str] = None


class AgentAction(BaseModel):
    kind: Literal["tool_call", "final"]
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    answer: Optional[str] = None
    raw: Optional[str] = None
    token_usage: Optional[Dict[str, Any]] = None


class AgentResult(BaseModel):
    answer: str
    attempts: int
    attempted_answers: List[str]
    trace: Mapping[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    required: set[str] = Field(default_factory=set)
    optional: set[str] = Field(default_factory=set)
    max_limits: Mapping[str, int] = Field(default_factory=dict)


class ToolCallValidation(BaseModel):
    ok: bool
    call: Optional[ToolCall] = None
    error: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class AgentContext(BaseModel):
    prompt: str
    answer_choices: List[str]
    buffer: str = ""
    tool_calls_made: int = 0
    steps_run: int = 0


__all__ = [
    "AgentAction",
    "AgentContext",
    "AgentRequest",
    "AgentResult",
    "ToolCall",
    "ToolCallValidation",
    "ToolResult",
    "ToolSpec",
]
