"""Typed representation of contract answer records."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ContractAnswer(BaseModel):
    """Pydantic model describing a normalized contract answer."""

    model_config = ConfigDict(from_attributes=True)

    answer_id: str
    contract_id: str
    answer_index: Optional[int] = None
    text: str
    prob: Optional[float] = None
    pool_yes: Optional[float] = Field(default=None, alias="poolYes")
    pool_no: Optional[float] = Field(default=None, alias="poolNo")
    is_other: Optional[bool] = Field(default=None, alias="isOther")
    created_time: Optional[datetime] = None
    total_liquidity: Optional[float] = Field(default=None, alias="totalLiquidity")
    source: str = "from_payload"

    def to_db_dict(self) -> dict:
        """Return a dictionary suitable for database insertion."""

        return self.model_dump(by_alias=False)


__all__ = ["ContractAnswer"]
