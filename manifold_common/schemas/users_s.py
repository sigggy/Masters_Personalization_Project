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


class UserClean(Base):
    __tablename__ = "users_clean"
    __table_args__ = (
        Index("idx_users_clean_username", "username"),
        Index("idx_users_clean_referred_by", "referred_by_user_id"),
    )

    id = Column(String, primary_key=True)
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


class UserRaw(Base):
    __tablename__ = "users_raw"

    id = Column(String, primary_key=True)
    payload = Column(JSONB, nullable=False)
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

__all__ = ["Base", "UserClean", "UserRaw"]
