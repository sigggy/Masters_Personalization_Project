from sqlalchemy import BigInteger

from ._base import (
    Base,
    Boolean,
    Column,
    DateTime,
    Index,
    JSONB,
    Numeric,
    String,
    Text,
    func,
)


class StageBetRaw(Base):
    __tablename__ = "bets_raw"
    __table_args__ = (
        Index("idx_stage_bets_raw_id", "id"),
        Index("idx_stage_bets_raw_fetched_at", "fetched_at"),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    fetched_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    endpoint = Column(Text, nullable=False)
    id = Column(String, nullable=False)
    payload = Column(JSONB, nullable=False)


class StageBetClean(Base):
    __tablename__ = "bets_clean"
    __table_args__ = (
        Index("idx_stage_bets_clean_id", "id"),
        Index("idx_stage_bets_clean_user_created", "user_id", "created_time"),
        Index("idx_stage_bets_clean_contract_created", "contract_id", "created_time"),
        Index("idx_stage_bets_clean_created_time", "created_time"),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    staged_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    id = Column(String, nullable=False)
    user_id = Column(String, nullable=False)
    contract_id = Column(String, nullable=False)
    answer_id = Column(String)
    created_time = Column(DateTime(timezone=True), nullable=False)
    updated_time = Column(DateTime(timezone=True))
    amount = Column(Numeric, nullable=False)
    loan_amount = Column(Numeric)
    outcome = Column(String, nullable=False)
    shares = Column(Numeric, nullable=False)
    prob_before = Column(Numeric, nullable=False)
    prob_after = Column(Numeric, nullable=False)
    liquidity_fee = Column(Numeric)
    creator_fee = Column(Numeric)
    platform_fee = Column(Numeric)
    is_api = Column(Boolean)
    is_redemption = Column(Boolean, nullable=False)
    challenge_slug = Column(String)
    reply_to_comment_id = Column(String)
    bet_group_id = Column(String)
    limit_prob = Column(Numeric)
    is_cancelled = Column(Boolean)
    order_amount = Column(Numeric)
    is_filled = Column(Boolean)
    expires_at = Column(DateTime(timezone=True))
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


__all__ = ["StageBetClean", "StageBetRaw"]
