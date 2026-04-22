"""Pydantic models for the strong_users helper table."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class StrongUser(BaseModel):
    """Denormalized summary for highly active users."""

    model_config = ConfigDict(from_attributes=True)

    user_id: str
    bet_count: int
    comment_count: int
    refreshed_at: datetime


__all__ = ["StrongUser"]
