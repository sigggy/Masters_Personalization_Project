"""SQLAlchemy schema definition for the strong_users helper table."""

from __future__ import annotations

from ._base import (
    Base,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    func,
)


class StrongUser(Base):
    __tablename__ = "strong_users"

    user_id = Column(
        String,
        ForeignKey("users_clean.id"),
        primary_key=True,
    )
    bet_count = Column(Integer, nullable=False)
    comment_count = Column(Integer, nullable=False)
    refreshed_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


__all__ = ["StrongUser"]
