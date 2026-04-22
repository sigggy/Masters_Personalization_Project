"""Embedding-related API endpoints."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import Select, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from manifold_common.models import (
    BetEmbeddingUpsertRequest,
    BetEmbeddingUpsertResponse,
    CommentEmbeddingUpsertRequest,
    CommentEmbeddingUpsertResponse,
    PendingBet,
    PendingComment,
)
from manifold_common.schemas.bets_s import BetClean as BetCleanTable
from manifold_common.schemas.contracts_s import ContractClean as ContractCleanTable
from manifold_common.schemas.embeddings_s import (
    BetEmbedding as BetEmbeddingTable,
    CommentEmbedding as CommentEmbeddingTable,
)
from manifold_common.schemas.strong_users_s import StrongUser as StrongUserTable
from manifold_common.schemas.stage_bets_s import StageBetClean as StageBetCleanTable
from manifold_common.schemas.stage_comments_s import (
    StageCommentClean as StageCommentCleanTable,
)
from manifold_common.schemas.stage_contracts_s import (
    StageContractClean as StageContractCleanTable,
)
from manifold_common.schemas.stage_embeddings_s import (
    StageBetEmbedding as StageBetEmbeddingTable,
    StageCommentEmbedding as StageCommentEmbeddingTable,
)
from manifold_common.schemas.stage_strong_users_s import (
    StageStrongUser as StageStrongUserTable,
)

from ..db import get_session
from ..embeddings.constants import DEFAULT_BATCH_SIZE, DEFAULT_UPSERT_BATCH_SIZE
from ..security import require_api_key

router = APIRouter(
    prefix="/embeddings",
    tags=["embeddings"],
    dependencies=[Depends(require_api_key)],
)

CLAIM_TTL = timedelta(minutes=30)

CLAIM_PENDING_COMMENTS_SQL = text(
    """
    WITH to_claim AS (
        SELECT
            c.id,
            c.user_id,
            c.contract_id,
            c.text
        FROM comments_clean AS c
        JOIN strong_users AS su
            ON su.user_id = c.user_id
        LEFT JOIN comment_embeddings ce
            ON ce.comment_id = c.id
        WHERE ce.comment_id IS NULL
          AND (c.claimed_at IS NULL OR c.claimed_at < :claim_cutoff)
        ORDER BY c.created_time
        FOR UPDATE SKIP LOCKED
        LIMIT :limit
    )
    UPDATE comments_clean AS c
    SET claimed_at = NOW()
    FROM to_claim
    WHERE c.id = to_claim.id
    RETURNING
        to_claim.id AS comment_id,
        to_claim.user_id AS user_id,
        to_claim.contract_id AS contract_id,
        to_claim.text AS text
    """
)


def _build_pending_bet_query() -> Select:
    return (
        select(
            BetCleanTable.id.label("bet_id"),
            BetCleanTable.user_id,
            BetCleanTable.contract_id,
            ContractCleanTable.question,
        )
        .join(
            ContractCleanTable,
            ContractCleanTable.id == BetCleanTable.contract_id,
        )
        .join(
            StrongUserTable,
            StrongUserTable.user_id == BetCleanTable.user_id,
        )
        .outerjoin(
            BetEmbeddingTable,
            BetEmbeddingTable.bet_id == BetCleanTable.id,
        )
        .where(BetEmbeddingTable.bet_id.is_(None))
        .order_by(BetCleanTable.created_time.asc())
    )


def _build_pending_stage_bet_query() -> Select:
    return (
        select(
            StageBetCleanTable.id.label("bet_id"),
            StageBetCleanTable.user_id,
            StageBetCleanTable.contract_id,
            StageContractCleanTable.question,
        )
        .join(
            StageContractCleanTable,
            StageContractCleanTable.id == StageBetCleanTable.contract_id,
        )
        .join(
            StageStrongUserTable,
            StageStrongUserTable.user_id == StageBetCleanTable.user_id,
        )
        .outerjoin(
            StageBetEmbeddingTable,
            StageBetEmbeddingTable.bet_id == StageBetCleanTable.id,
        )
        .where(StageBetEmbeddingTable.bet_id.is_(None))
        .order_by(StageBetCleanTable.created_time.asc())
    )


def _chunked(iterable: Sequence, size: int) -> Iterable[Sequence]:
    for start in range(0, len(iterable), size):
        yield iterable[start : start + size]


def _claim_pending_comments(session: Session, *, limit: int) -> list[PendingComment]:
    claim_cutoff = datetime.now(timezone.utc) - CLAIM_TTL
    rows = session.execute(
        CLAIM_PENDING_COMMENTS_SQL,
        {
            "limit": limit,
            "claim_cutoff": claim_cutoff,
        },
    ).mappings().all()
    session.commit()
    return [
        PendingComment(
            comment_id=row["comment_id"],
            user_id=row["user_id"],
            contract_id=row["contract_id"],
            text=row["text"],
        )
        for row in rows
    ]


@router.get(
    "/bets/pending",
    response_model=list[PendingBet],
    summary="Fetch bets that still need embeddings.",
    status_code=status.HTTP_200_OK,
)
def get_pending_bets(
    limit: int = Query(
        DEFAULT_BATCH_SIZE,
        ge=1,
        le=2000,
        description="Maximum number of bets to return.",
    ),
    session: Session = Depends(get_session),
) -> list[PendingBet]:
    stmt = _build_pending_bet_query().limit(limit)
    rows = session.execute(stmt).all()
    return [
        PendingBet(
            bet_id=row.bet_id,
            user_id=row.user_id,
            contract_id=row.contract_id,
            question=row.question,
        )
        for row in rows
    ]


@router.get(
    "/stage/bets/pending",
    response_model=list[PendingBet],
    summary="Fetch staged bets that still need embeddings.",
    status_code=status.HTTP_200_OK,
)
def get_pending_stage_bets(
    limit: int = Query(
        DEFAULT_BATCH_SIZE,
        ge=1,
        le=2000,
        description="Maximum number of bets to return.",
    ),
    session: Session = Depends(get_session),
) -> list[PendingBet]:
    stmt = _build_pending_stage_bet_query().limit(limit)
    rows = session.execute(stmt).all()
    return [
        PendingBet(
            bet_id=row.bet_id,
            user_id=row.user_id,
            contract_id=row.contract_id,
            question=row.question,
        )
        for row in rows
    ]


@router.post(
    "/bets",
    response_model=BetEmbeddingUpsertResponse,
    summary="Upsert embeddings for a batch of bets.",
    status_code=status.HTTP_200_OK,
)
def upsert_bet_embeddings(
    request: BetEmbeddingUpsertRequest,
    session: Session = Depends(get_session),
) -> BetEmbeddingUpsertResponse:
    records = [
        {
            "bet_id": payload.bet_id,
            "user_id": payload.user_id,
            "contract_id": payload.contract_id,
            "embedding": payload.embedding,
            "model_name": payload.model_name,
            "model_version": payload.model_version,
        }
        for payload in request.embeddings
    ]

    for chunk in _chunked(records, DEFAULT_UPSERT_BATCH_SIZE):
        stmt = insert(BetEmbeddingTable).values(list(chunk))
        stmt = stmt.on_conflict_do_update(
            index_elements=[BetEmbeddingTable.bet_id],
            set_={
                "embedding": stmt.excluded.embedding,
                "model_name": stmt.excluded.model_name,
                "model_version": stmt.excluded.model_version,
                "embedded_at": func.now(),
            },
        )
        session.execute(stmt)

    session.commit()
    return BetEmbeddingUpsertResponse(upserted=len(records))


@router.post(
    "/stage/bets",
    response_model=BetEmbeddingUpsertResponse,
    summary="Upsert embeddings for a batch of staged bets.",
    status_code=status.HTTP_200_OK,
)
def upsert_stage_bet_embeddings(
    request: BetEmbeddingUpsertRequest,
    session: Session = Depends(get_session),
) -> BetEmbeddingUpsertResponse:
    records = [
        {
            "bet_id": payload.bet_id,
            "user_id": payload.user_id,
            "contract_id": payload.contract_id,
            "embedding": payload.embedding,
            "model_name": payload.model_name,
            "model_version": payload.model_version,
        }
        for payload in request.embeddings
    ]

    for chunk in _chunked(records, DEFAULT_UPSERT_BATCH_SIZE):
        stmt = insert(StageBetEmbeddingTable).values(list(chunk))
        stmt = stmt.on_conflict_do_update(
            index_elements=[StageBetEmbeddingTable.bet_id],
            set_={
                "embedding": stmt.excluded.embedding,
                "model_name": stmt.excluded.model_name,
                "model_version": stmt.excluded.model_version,
                "embedded_at": func.now(),
            },
        )
        session.execute(stmt)

    session.commit()
    return BetEmbeddingUpsertResponse(upserted=len(records))


@router.get(
    "/comments/pending",
    response_model=list[PendingComment],
    summary="Fetch comments that still need embeddings.",
    status_code=status.HTTP_200_OK,
)
def get_pending_comments(
    limit: int = Query(
        DEFAULT_BATCH_SIZE,
        ge=1,
        le=2000,
        description="Maximum number of comments to return.",
    ),
    session: Session = Depends(get_session),
) -> list[PendingComment]:
    return _claim_pending_comments(session, limit=limit)


@router.get(
    "/stage/comments/pending",
    response_model=list[PendingComment],
    summary="Fetch staged comments that still need embeddings.",
    status_code=status.HTTP_200_OK,
)
def get_pending_stage_comments(
    limit: int = Query(
        DEFAULT_BATCH_SIZE,
        ge=1,
        le=2000,
        description="Maximum number of comments to return.",
    ),
    session: Session = Depends(get_session),
) -> list[PendingComment]:
    stmt = (
        select(
            StageCommentCleanTable.id.label("comment_id"),
            StageCommentCleanTable.user_id,
            StageCommentCleanTable.contract_id,
            StageCommentCleanTable.text,
        )
        .join(
            StageStrongUserTable,
            StageStrongUserTable.user_id == StageCommentCleanTable.user_id,
        )
        .outerjoin(
            StageCommentEmbeddingTable,
            StageCommentEmbeddingTable.comment_id == StageCommentCleanTable.id,
        )
        .where(StageCommentEmbeddingTable.comment_id.is_(None))
        .order_by(StageCommentCleanTable.created_time.asc())
        .limit(limit)
    )
    rows = session.execute(stmt).all()
    return [
        PendingComment(
            comment_id=row.comment_id,
            user_id=row.user_id,
            contract_id=row.contract_id,
            text=row.text,
        )
        for row in rows
    ]


@router.post(
    "/comments",
    response_model=CommentEmbeddingUpsertResponse,
    summary="Upsert embeddings for a batch of comments.",
    status_code=status.HTTP_200_OK,
)
def upsert_comment_embeddings(
    request: CommentEmbeddingUpsertRequest,
    session: Session = Depends(get_session),
) -> CommentEmbeddingUpsertResponse:
    records = [
        {
            "comment_id": payload.comment_id,
            "embedding": payload.embedding,
        }
        for payload in request.embeddings
    ]

    for chunk in _chunked(records, DEFAULT_UPSERT_BATCH_SIZE):
        stmt = insert(CommentEmbeddingTable).values(list(chunk))
        stmt = stmt.on_conflict_do_update(
            index_elements=[CommentEmbeddingTable.comment_id],
            set_={
                "embedding": stmt.excluded.embedding,
                "embedded_at": func.now(),
            },
        )
        session.execute(stmt)

    session.commit()
    return CommentEmbeddingUpsertResponse(upserted=len(records))


@router.post(
    "/stage/comments",
    response_model=CommentEmbeddingUpsertResponse,
    summary="Upsert embeddings for a batch of staged comments.",
    status_code=status.HTTP_200_OK,
)
def upsert_stage_comment_embeddings(
    request: CommentEmbeddingUpsertRequest,
    session: Session = Depends(get_session),
) -> CommentEmbeddingUpsertResponse:
    records = [
        {
            "comment_id": payload.comment_id,
            "embedding": payload.embedding,
        }
        for payload in request.embeddings
    ]

    for chunk in _chunked(records, DEFAULT_UPSERT_BATCH_SIZE):
        stmt = insert(StageCommentEmbeddingTable).values(list(chunk))
        stmt = stmt.on_conflict_do_update(
            index_elements=[StageCommentEmbeddingTable.comment_id],
            set_={
                "embedding": stmt.excluded.embedding,
                "embedded_at": func.now(),
            },
        )
        session.execute(stmt)

    session.commit()
    return CommentEmbeddingUpsertResponse(upserted=len(records))
