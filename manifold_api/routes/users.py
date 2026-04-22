"""User-centric API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from manifold_common.models import (
    BetClean as BetCleanModel,
    CommentClean as CommentCleanModel,
    ContractClean as ContractCleanModel,
    StrongUser as StrongUserModel,
    UserClean as UserCleanModel,
)
from manifold_common.schemas.bets_s import BetClean as BetCleanTable
from manifold_common.schemas.comments_s import CommentClean as CommentCleanTable
from manifold_common.schemas.contracts_s import ContractClean as ContractCleanTable
from manifold_common.schemas.strong_users_s import StrongUser as StrongUserTable
from manifold_common.schemas.users_s import UserClean as UserCleanTable

from ..db import get_session
from ..security import require_api_key

router = APIRouter(
    prefix="/users",
    tags=["users"],
    dependencies=[Depends(require_api_key)],
)


def _get_user_or_404(session: Session, user_id: str) -> UserCleanModel:
    record = session.get(UserCleanTable, user_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{user_id}' was not found.",
        )
    return UserCleanModel.model_validate(record, from_attributes=True)


@router.get("/{user_id}", response_model=UserCleanModel, summary="Get a user's metadata")
def get_user(user_id: str, session: Session = Depends(get_session)) -> UserCleanModel:
    """Return the cleaned metadata for a single user."""
    return _get_user_or_404(session, user_id)


@router.get(
    "/{user_id}/bets",
    response_model=List[BetCleanModel],
    summary="List bets placed by a user",
)
def get_user_bets(
    user_id: str,
    session: Session = Depends(get_session),
    start_time: Optional[datetime] = Query(
        None, description="Return bets created at or after this timestamp (ISO 8601)."
    ),
    end_time: Optional[datetime] = Query(
        None, description="Return bets created before this timestamp (ISO 8601)."
    ),
    limit: int = Query(200, ge=1, le=1000, description="Maximum number of bets to return."),
) -> List[BetCleanModel]:
    """Retrieve bets for the given user, optionally time-bounded."""
    _get_user_or_404(session, user_id)

    stmt: Select = select(BetCleanTable).where(BetCleanTable.user_id == user_id)

    if start_time:
        stmt = stmt.where(BetCleanTable.created_time >= start_time)
    if end_time:
        stmt = stmt.where(BetCleanTable.created_time < end_time)

    stmt = stmt.order_by(BetCleanTable.created_time.desc()).limit(limit)

    bets = session.execute(stmt).scalars().all()

    return [
        BetCleanModel.model_validate(bet, from_attributes=True)
        for bet in bets
    ]


@router.get(
    "/{user_id}/comments",
    response_model=List[CommentCleanModel],
    summary="List comments authored by a user",
)
def get_user_comments(
    user_id: str,
    session: Session = Depends(get_session),
    limit: int = Query(200, ge=1, le=1000, description="Maximum number of comments to return."),
) -> List[CommentCleanModel]:
    """Return user-authored comments."""
    _get_user_or_404(session, user_id)

    stmt = (
        select(CommentCleanTable)
        .where(CommentCleanTable.user_id == user_id)
        .order_by(CommentCleanTable.created_time.desc())
        .limit(limit)
    )

    comments = session.execute(stmt).scalars().all()

    return [
        CommentCleanModel.model_validate(comment, from_attributes=True)
        for comment in comments
    ]


@router.get(
    "/strong",
    response_model=List[StrongUserModel],
    summary="List highly active users",
)
def get_strong_users(
    session: Session = Depends(get_session),
    limit: int = Query(100, ge=1, le=500, description="Maximum number of users to return."),
) -> List[StrongUserModel]:
    """Return users meeting the strong-user thresholds (>=100 bets and >=100 comments)."""
    stmt = (
        select(StrongUserTable)
        .order_by(
            StrongUserTable.bet_count.desc(),
            StrongUserTable.comment_count.desc(),
            StrongUserTable.user_id.asc(),
        )
        .limit(limit)
    )

    records = session.execute(stmt).scalars().all()

    return [
        StrongUserModel.model_validate(record, from_attributes=True)
        for record in records
    ]

@router.get(
    "/{user_id}/contracts",
    response_model=List[ContractCleanModel],
    summary="List contracts created by a user",
)
def get_user_contracts(
    user_id: str,
    session: Session = Depends(get_session),
    limit: int = Query(200, ge=1, le=1000, description="Maximum number of contracts to return."),
) -> List[ContractCleanModel]:
    """Return markets created by the specified user."""
    _get_user_or_404(session, user_id)

    stmt = (
        select(ContractCleanTable)
        .where(ContractCleanTable.creator_id == user_id)
        .order_by(ContractCleanTable.created_time.desc())
        .limit(limit)
    )

    contracts = session.execute(stmt).scalars().all()

    return [
        ContractCleanModel.model_validate(contract, from_attributes=True)
        for contract in contracts
    ]
