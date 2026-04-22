"""SQLAlchemy schema definitions for stage embedding tables."""

from __future__ import annotations

from pgvector.sqlalchemy import Vector

from ._base import (
    Base,
    Column,
    DateTime,
    Index,
    String,
    Text,
    func,
)


class StageBetEmbedding(Base):
    __tablename__ = "bet_embeddings"
    __table_args__ = (
        Index("idx_stage_bet_embeddings_user", "user_id"),
        Index("idx_stage_bet_embeddings_contract_user", "contract_id", "user_id"),
        Index(
            "idx_stage_bet_embeddings_vector",
            "embedding",
            postgresql_using="ivfflat",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"lists": 100},
        ),
        {"schema": "stage"},
    )

    bet_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False)
    contract_id = Column(String, nullable=False)
    embedding = Column(Vector(1024))
    model_name = Column(Text)
    model_version = Column(Text)
    embedded_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class StageCommentEmbedding(Base):
    __tablename__ = "comment_embeddings"
    __table_args__ = (
        Index(
            "idx_stage_comment_embeddings_vector",
            "embedding",
            postgresql_using="ivfflat",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"lists": 100},
        ),
        {"schema": "stage"},
    )

    comment_id = Column(String, primary_key=True)
    embedding = Column(Vector(1024), nullable=False)
    embedded_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


__all__ = ["StageBetEmbedding", "StageCommentEmbedding"]
