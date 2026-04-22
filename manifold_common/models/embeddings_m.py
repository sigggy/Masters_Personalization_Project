"""Typed representations of embedding rows and payloads for bets and comments."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, conlist


class PendingBet(BaseModel):
    """Response model for bets that require embeddings."""

    bet_id: str = Field(..., description="Unique identifier for the bet.")
    user_id: str = Field(..., description="User who placed the bet.")
    contract_id: str = Field(..., description="Contract tied to the bet.")
    question: str = Field(..., description="Human-readable question for the contract.")


class BetEmbeddingPayload(BaseModel):
    """Single embedding payload to be upserted."""

    bet_id: str = Field(..., description="Bet identifier that the embedding belongs to.")
    user_id: str = Field(..., description="User identifier associated with the bet.")
    contract_id: str = Field(..., description="Contract identifier associated with the bet.")
    embedding: conlist(float, min_length=1) = Field(
        ...,
        description="Vector embedding produced by the model.",
    )
    model_name: str = Field(
        default="BAAI/bge-m3",
        description="Embedding model name used to generate the vector.",
    )
    model_version: str = Field(
        default="v1",
        description="Embedding model version identifier.",
    )


class BetEmbeddingUpsertRequest(BaseModel):
    """Envelope for batched embedding upserts."""

    embeddings: conlist(BetEmbeddingPayload, min_length=1) = Field(
        ...,
        description="Batch of embeddings to persist.",
    )


class BetEmbeddingUpsertResponse(BaseModel):
    """Response returned after embeddings are persisted."""

    upserted: NonNegativeInt = Field(
        ...,
        description="Total number of embeddings written or updated.",
    )


class BetEmbedding(BaseModel):
    """Embedding metadata for a bet belonging to a strong user."""

    model_config = ConfigDict(from_attributes=True)

    bet_id: str
    user_id: str
    contract_id: str
    embedding: Optional[List[float]] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    embedded_at: datetime


class PendingComment(BaseModel):
    """Response model for comments that require embeddings."""

    comment_id: str = Field(..., description="Unique identifier for the comment.")
    user_id: str = Field(..., description="Author of the comment.")
    contract_id: Optional[str] = Field(
        default=None, description="Contract referenced by the comment, if any."
    )
    text: str = Field(..., description="Normalized comment text to embed.")


class CommentEmbeddingPayload(BaseModel):
    """Single embedding payload for a comment."""

    comment_id: str = Field(..., description="Comment identifier the embedding belongs to.")
    embedding: conlist(float, min_length=1) = Field(
        ...,
        description="Vector embedding produced by the model.",
    )


class CommentEmbeddingUpsertRequest(BaseModel):
    """Envelope for batched comment embedding upserts."""

    embeddings: conlist(CommentEmbeddingPayload, min_length=1) = Field(
        ...,
        description="Batch of comment embeddings to persist.",
    )


class CommentEmbeddingUpsertResponse(BaseModel):
    """Response returned after comment embeddings are persisted."""

    upserted: NonNegativeInt = Field(
        ...,
        description="Total number of comment embeddings written or updated.",
    )


class CommentEmbedding(BaseModel):
    """Embedding metadata for a comment."""

    model_config = ConfigDict(from_attributes=True)

    comment_id: str
    embedding: Optional[List[float]] = None
    embedded_at: datetime


__all__ = [
    "BetEmbedding",
    "BetEmbeddingPayload",
    "BetEmbeddingUpsertRequest",
    "BetEmbeddingUpsertResponse",
    "CommentEmbedding",
    "CommentEmbeddingPayload",
    "CommentEmbeddingUpsertRequest",
    "CommentEmbeddingUpsertResponse",
    "PendingComment",
    "PendingBet",
]
