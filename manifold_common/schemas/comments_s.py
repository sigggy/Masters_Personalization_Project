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


class CommentClean(Base):
    __tablename__ = "comments_clean"
    __table_args__ = (
        Index("idx_comments_clean_user", "user_id"),
        Index("idx_comments_clean_contract", "contract_id"),
        Index("idx_comments_clean_created_time", text("created_time DESC")),
    )

    id = Column(String, primary_key=True)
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
    collected_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    claimed_at = Column(DateTime(timezone=True))


class CommentRaw(Base):
    __tablename__ = "comments_raw"

    id = Column(String, primary_key=True)
    payload = Column(JSONB, nullable=False)
    collected_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


__all__ = ["CommentClean", "CommentRaw"]
