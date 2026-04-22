from ._base import (
    Base,
    Boolean,
    Column,
    DateTime,
    Index,
    JSONB,
    Numeric,
    String,
    func,
)

class BetClean(Base):
    __tablename__ = "bets_clean"
    __table_args__ = (
        Index("idx_bets_clean_user", "user_id"),
        Index("idx_bets_clean_contract", "contract_id"),
    )

    id = Column(String, primary_key=True)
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


class BetRaw(Base):
    __tablename__ = "bets_raw"

    id = Column(String, primary_key=True)
    payload = Column(JSONB, nullable=False)
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


__all__ = ["BetClean", "BetRaw"]
