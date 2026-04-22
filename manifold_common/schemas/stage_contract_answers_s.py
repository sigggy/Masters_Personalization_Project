from ._base import (
    Base,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    text as sql_text,
)


class StageContractAnswer(Base):
    __tablename__ = "contract_answers"
    __table_args__ = (
        Index("idx_stage_contract_answers_contract", "contract_id"),
        {"schema": "stage"},
    )

    answer_id = Column(String, primary_key=True)
    contract_id = Column(String, nullable=False)
    answer_index = Column(Integer)
    text = Column(Text, nullable=False)
    prob = Column(Numeric)
    pool_yes = Column(Numeric)
    pool_no = Column(Numeric)
    is_other = Column(Boolean)
    created_time = Column(DateTime(timezone=True))
    total_liquidity = Column(Numeric)
    source = Column(String, nullable=False, server_default=sql_text("'from_payload'"))


__all__ = ["StageContractAnswer"]
