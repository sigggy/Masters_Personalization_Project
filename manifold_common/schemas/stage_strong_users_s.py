from ._base import (
    Base,
    Column,
    DateTime,
    Integer,
    String,
)


class StageStrongUser(Base):
    __tablename__ = "strong_users"
    __table_args__ = {"schema": "stage"}

    user_id = Column(String, primary_key=True)
    bet_count = Column(Integer, nullable=False)
    comment_count = Column(Integer, nullable=False)
    refreshed_at = Column(DateTime(timezone=True), nullable=False)


__all__ = ["StageStrongUser"]
