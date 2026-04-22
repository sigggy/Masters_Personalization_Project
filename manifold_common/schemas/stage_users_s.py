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


class StageUserRaw(Base):
    __tablename__ = "users_raw"
    __table_args__ = (
        Index("idx_stage_users_raw_id", "id"),
        Index("idx_stage_users_raw_fetched_at", "fetched_at"),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    fetched_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    endpoint = Column(Text, nullable=False)
    id = Column(String, nullable=False)
    payload = Column(JSONB, nullable=False)


class StageUserClean(Base):
    __tablename__ = "users_clean"
    __table_args__ = (
        Index("idx_stage_users_clean_id", "id"),
        Index("idx_stage_users_clean_username", "username"),
        Index("idx_stage_users_clean_staged_at", "staged_at"),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    staged_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    id = Column(String, nullable=False)
    username = Column(String, nullable=False)
    name = Column(String, nullable=False)
    avatar_url = Column(Text)
    bio = Column(Text)
    website = Column(Text)
    banner_url = Column(Text)
    discord_handle = Column(String)
    twitter_handle = Column(String)
    created_time = Column(DateTime(timezone=True), nullable=False)
    last_updated_time = Column(DateTime(timezone=True))
    last_login = Column(DateTime(timezone=True))
    sweepstakes_verified_time = Column(DateTime(timezone=True))
    is_bot = Column(Boolean, nullable=False, server_default=text("false"))
    is_admin = Column(Boolean, nullable=False, server_default=text("false"))
    is_trustworthy = Column(Boolean, nullable=False, server_default=text("false"))
    is_banned = Column(Boolean)
    is_banned_from_mana = Column(Boolean)
    is_banned_from_sweepcash = Column(Boolean)
    is_advanced_trader = Column(Boolean)
    id_verified = Column(Boolean)
    verified_phone = Column(Boolean)
    sweepstakes_verified = Column(Boolean)
    kyc_status = Column(String)
    referred_by_user_id = Column(String)
    total_profit = Column(Numeric)
    total_volume = Column(Numeric)
    current_betting_streak = Column(Integer)
    follower_count = Column(Integer)
    creator_traders = Column(JSONB, nullable=False)
    next_loan_cached = Column(Numeric)
    resolved_profit_adjustment = Column(Numeric)
    balance = Column(Numeric, nullable=False)
    cash_balance = Column(Numeric)
    spice_balance = Column(Numeric)
    total_deposits = Column(Numeric, nullable=False)
    total_cash_deposits = Column(Numeric)
    url = Column(Text)
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


__all__ = ["StageUserClean", "StageUserRaw"]
