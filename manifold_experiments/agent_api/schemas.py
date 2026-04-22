from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field


class ErrorCode(str, Enum):
    UNAUTHORIZED = "UNAUTHORIZED"
    INVALID_REQUEST = "INVALID_REQUEST"
    TOO_LARGE = "TOO_LARGE"
    TIMEOUT = "TIMEOUT"
    OVERLOADED = "OVERLOADED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ToolErrorResponse(BaseModel):
    code: ErrorCode
    message: str
    retryable: bool = False


class ToolResponse(BaseModel):
    ok: bool
    data: Optional[Mapping[str, Any]] = None
    error: Optional[ToolErrorResponse] = None
    warnings: List[str] = Field(default_factory=list)
    elapsed_ms: Optional[int] = None


class ToolRequestBase(BaseModel):
    model_config = ConfigDict(frozen=True)

    as_of_time: datetime


class ContractActivitySummaryRequest(ToolRequestBase):
    contract_id: str
    window_days: int = 7


class ListUserBetsRecentRequest(ToolRequestBase):
    user_id: str
    limit: int = 7


class GetUserBetStatsRequest(ToolRequestBase):
    user_id: str


class GetContractBetStatsRequest(ToolRequestBase):
    contract_id: str


class UserBetEmbeddingFilters(BaseModel):
    model_config = ConfigDict(frozen=True)

    contract_id: Optional[str] = None


class SearchUserBetEmbeddingsRequest(ToolRequestBase):
    user_id: str
    query_text: str
    top_k: int = 7
    filters: Optional[UserBetEmbeddingFilters] = None


class SearchContractCommentEmbeddingsRequest(ToolRequestBase):
    contract_id: str
    query_text: str
    top_k: int = 7


class BetRecord(BaseModel):
    bet_id: str
    contract_id: str
    created_time: datetime
    outcome: Optional[str] = None
    amount: Optional[float] = None
    answer_text: Optional[str] = None
    contract_question: Optional[str] = None
    similarity: Optional[float] = None


class CommentRecord(BaseModel):
    comment_id: str
    contract_id: Optional[str] = None
    created_time: datetime
    user_id: str
    text: str
    similarity: Optional[float] = None


class ContractActivitySummary(BaseModel):
    contract_id: str
    as_of_time: datetime
    window_days: int
    bet_count: int
    unique_bettors: int
    total_amount: float
    outcome_split: Dict[str, int]
    answer_split: Dict[str, int]
    comment_count: int
    unique_commenters: int
    recent_bets: List[BetRecord]
    recent_comments: List[CommentRecord]


class ListUserBetsRecentResponse(BaseModel):
    user_id: str
    as_of_time: datetime
    limit: int
    bets: List[BetRecord]


class BetStatsResponse(BaseModel):
    subject_id: str
    as_of_time: datetime
    bet_count: int
    total_amount: float
    unique_bettors: Optional[int] = None
    unique_contracts: Optional[int] = None
    outcome_split: Dict[str, int]
    answer_split: Dict[str, int]


class SearchUserBetEmbeddingsResponse(BaseModel):
    user_id: str
    as_of_time: datetime
    top_k: int
    results: List[BetRecord]


class SearchContractCommentEmbeddingsResponse(BaseModel):
    contract_id: str
    as_of_time: datetime
    top_k: int
    results: List[CommentRecord]
