from sqlalchemy import BigInteger

from ._base import (
    Base,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    JSONB,
    Numeric,
    String,
    Text,
    func,
    text,
)


class StageCommentRaw(Base):
    __tablename__ = "comments_raw"
    __table_args__ = (
        Index("idx_stage_comments_raw_id", "id"),
        Index("idx_stage_comments_raw_fetched_at", "fetched_at"),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    fetched_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    endpoint = Column(Text, nullable=False)
    id = Column(String, nullable=False)
    payload = Column(JSONB, nullable=False)


class StageCommentClean(Base):
    __tablename__ = "comments_clean"
    __table_args__ = (
        Index("idx_stage_comments_clean_id", "id"),
        Index("idx_stage_comments_clean_user", "user_id"),
        Index("idx_stage_comments_clean_contract", "contract_id"),
        Index("idx_stage_comments_clean_created_time", text("created_time DESC")),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    staged_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    id = Column(String, nullable=False)
    comment_type = Column(String, nullable=False)
    user_id = Column(String, nullable=False)
    contract_id = Column(String)
    reply_to_comment_id = Column(String)
    created_time = Column(DateTime(timezone=True), nullable=False)
    content = Column(JSONB, nullable=False)
    text = Column(Text, nullable=False)
    likes = Column(Integer)
    dislikes = Column(Integer)
    hidden = Column(Boolean)
    pinned = Column(Boolean)
    deleted = Column(Boolean)
    edited_time = Column(DateTime(timezone=True))
    is_api = Column(Boolean)
    user_username = Column(String, nullable=False)
    user_name = Column(String, nullable=False)
    user_avatar_url = Column(Text)
    bet_id = Column(String)
    bettor_id = Column(String)
    bettor_username = Column(String)
    bet_amount = Column(Numeric)
    bet_outcome = Column(String)
    visibility = Column(String)
    bounty_awarded = Column(Numeric)
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    claimed_at = Column(DateTime(timezone=True))


__all__ = ["StageCommentClean", "StageCommentRaw"]
