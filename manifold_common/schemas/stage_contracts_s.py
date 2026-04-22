from sqlalchemy import BigInteger

from ._base import (
    ARRAY,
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
)


class StageContractRaw(Base):
    __tablename__ = "contracts_raw"
    __table_args__ = (
        Index("idx_stage_contracts_raw_id", "id"),
        Index("idx_stage_contracts_raw_fetched_at", "fetched_at"),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    fetched_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    endpoint = Column(Text, nullable=False)
    id = Column(String, nullable=False)
    payload = Column(JSONB, nullable=False)


class StageContractClean(Base):
    __tablename__ = "contracts_clean"
    __table_args__ = (
        Index("idx_stage_contracts_clean_id", "id"),
        Index("idx_stage_contracts_clean_created_time", "created_time"),
        Index("idx_stage_contracts_clean_updated_time", "last_updated_time"),
        Index(
            "idx_stage_contracts_clean_group_slugs",
            "group_slugs",
            postgresql_using="gin",
        ),
        {"schema": "stage"},
    )

    stage_row_id = Column(BigInteger, primary_key=True, autoincrement=True)
    staged_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    id = Column(String, nullable=False)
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


__all__ = ["StageContractClean", "StageContractRaw"]
