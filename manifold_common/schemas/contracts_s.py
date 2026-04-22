from ._base import (
    ARRAY,
    Base,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSONB,
    Numeric,
    String,
    Text,
    func,
    text,
)

class ContractClean(Base):
    __tablename__ = "contracts_clean"
    __table_args__ = (
        Index("idx_contracts_clean_creator", "creator_id"),
        Index("idx_contracts_clean_created_time", text("created_time DESC")),
        Index("idx_contracts_clean_updated_time", text("last_updated_time DESC")),
        Index(
            "idx_contracts_clean_group_slugs",
            "group_slugs",
            postgresql_using="gin",
        ),
    )

    id = Column(String, primary_key=True)
    slug = Column(String, nullable=False)
    creator_id = Column(String, nullable=False)
    creator_name = Column(String, nullable=False)
    creator_username = Column(String, nullable=False)
    question = Column(Text, nullable=False)
    description_raw = Column(Text)
    visibility = Column(String, nullable=False)
    token = Column(String, nullable=False)
    outcome_type = Column(String)
    mechanism = Column(String)
    created_time = Column(DateTime(timezone=True), nullable=False)
    last_updated_time = Column(DateTime(timezone=True), nullable=False)
    close_time = Column(DateTime(timezone=True))
    last_bet_time = Column(DateTime(timezone=True))
    last_comment_time = Column(DateTime(timezone=True))
    is_resolved = Column(Boolean, nullable=False)
    resolution = Column(String)
    resolution_probability = Column(Numeric)
    resolution_time = Column(DateTime(timezone=True))
    volume = Column(Numeric, nullable=False)
    volume_24h = Column(Numeric)
    popularity_score = Column(Numeric)
    view_count = Column(Numeric)
    unique_bettor_count = Column(Integer, nullable=False)
    deleted = Column(Boolean)
    group_slugs = Column(ARRAY(Text))
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class ContractRaw(Base):
    __tablename__ = "contracts_raw"

    id = Column(String, primary_key=True)
    payload = Column(JSONB, nullable=False)
    collected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class ContractAnswer(Base):
    __tablename__ = "contract_answers"

    answer_id = Column(String, primary_key=True)
    contract_id = Column(String, ForeignKey("contracts_clean.id", ondelete="CASCADE"), nullable=False, index=True)
    answer_index = Column(Integer)
    text = Column(Text, nullable=False)
    prob = Column(Numeric)
    pool_yes = Column(Numeric)
    pool_no = Column(Numeric)
    is_other = Column(Boolean)
    created_time = Column(DateTime(timezone=True))
    total_liquidity = Column(Numeric)
    source = Column(String, nullable=False, server_default="from_payload")


__all__ = ["ContractAnswer", "ContractClean", "ContractRaw"]
