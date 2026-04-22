from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.engine import RowMapping
from sqlalchemy.orm import Session


@dataclass(frozen=True)
class StrongestUserState:
    user_id: str
    bet_count: int
    comment_count: int
    epochs_completed: int
    epoch_target: int
    is_active: bool
    status: str
    best_val_metric: Optional[float]
    best_epoch: Optional[int]
    best_lambda: Optional[float]
    last_error: Optional[str]
    locked_by: Optional[str]
    updated_at: datetime


@dataclass(frozen=True)
class EpochCompletion:
    state: StrongestUserState
    improved: bool


@dataclass(frozen=True)
class UserActivitySnapshot:
    user_id: str
    is_active: bool


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def _state_from_row(row: RowMapping) -> StrongestUserState:
    updated_at = row.get("updated_at")
    if not isinstance(updated_at, datetime):
        raise RuntimeError("strongest_users.updated_at is missing or invalid.")
    return StrongestUserState(
        user_id=str(row["user_id"]),
        bet_count=int(row["bet_count"]),
        comment_count=int(row["comment_count"]),
        epochs_completed=int(row["epochs_completed"]),
        epoch_target=int(row["epoch_target"]),
        is_active=bool(row["is_active"]),
        status=str(row["status"]),
        best_val_metric=_optional_float(row.get("best_val_metric")),
        best_epoch=_optional_int(row.get("best_epoch")),
        best_lambda=_optional_float(row.get("best_lambda")),
        last_error=str(row["last_error"]) if row.get("last_error") is not None else None,
        locked_by=str(row["locked_by"]) if row.get("locked_by") is not None else None,
        updated_at=updated_at,
    )


_RETURN_COLUMNS = """
    su.user_id,
    su.bet_count,
    su.comment_count,
    su.epochs_completed,
    su.epoch_target,
    su.is_active,
    su.status,
    su.best_val_metric,
    su.best_epoch,
    su.best_lambda,
    su.last_error,
    su.locked_by,
    su.updated_at
"""


def list_active_user_ids(session: Session, *, limit: int) -> list[str]:
    stmt = text(
        """
        SELECT su.user_id
        FROM strongest_users su
        WHERE su.is_active = true
        ORDER BY su.bet_count DESC, su.comment_count DESC, su.user_id ASC
        LIMIT :limit
        """
    )
    rows: Sequence[RowMapping] = (
        session.execute(stmt, {"limit": int(limit)}).mappings().all()
    )
    return [str(row["user_id"]) for row in rows]


def count_available_users(session: Session) -> int:
    stmt = text(
        """
        SELECT COUNT(*) AS available_count
        FROM strongest_users su
        WHERE su.is_active = true
          AND su.status = 'idle'
          AND su.locked_by IS NULL
          AND (su.epoch_target = 0 OR su.epochs_completed < su.epoch_target)
        """
    )
    row = session.execute(stmt).mappings().first()
    if row is None:
        return 0
    return int(row["available_count"])


def deactivate_ineligible_user(
    session: Session,
    *,
    user_id: str,
    early_stopping_patience: Optional[int],
) -> bool:
    if early_stopping_patience is not None and int(early_stopping_patience) < 1:
        raise RuntimeError("early_stopping_patience must be >= 1 when provided.")
    stmt = text(
        """
        UPDATE strongest_users su
        SET is_active = false,
            status = 'idle',
            locked_by = NULL,
            last_error = CASE
                WHEN (
                    :early_stopping_patience IS NOT NULL
                    AND su.epochs_completed > 0
                    AND su.best_epoch IS NOT NULL
                    AND (su.epochs_completed - su.best_epoch) >= :early_stopping_patience
                ) THEN 'early_stopping'
                WHEN (su.epoch_target > 0 AND su.epochs_completed >= su.epoch_target)
                THEN 'epoch_target_reached'
                ELSE su.last_error
            END,
            updated_at = NOW()
        WHERE su.user_id = :user_id
          AND su.is_active = true
          AND su.status = 'idle'
          AND su.locked_by IS NULL
          AND (
              (su.epoch_target > 0 AND su.epochs_completed >= su.epoch_target)
              OR (
                  :early_stopping_patience IS NOT NULL
                  AND su.epochs_completed > 0
                  AND su.best_epoch IS NOT NULL
                  AND (su.epochs_completed - su.best_epoch) >= :early_stopping_patience
              )
          )
        RETURNING su.user_id
        """
    )
    try:
        row = session.execute(
            stmt,
            {
                "user_id": user_id,
                "early_stopping_patience": early_stopping_patience,
            },
        ).mappings().first()
        session.commit()
    except Exception:
        session.rollback()
        raise
    return row is not None


def get_user_activity_snapshot(
    session: Session,
    *,
    user_id: str,
) -> Optional[UserActivitySnapshot]:
    stmt = text(
        """
        SELECT su.user_id, su.is_active
        FROM strongest_users su
        WHERE su.user_id = :user_id
        """
    )
    row = session.execute(stmt, {"user_id": user_id}).mappings().first()
    if row is None:
        return None
    return UserActivitySnapshot(
        user_id=str(row["user_id"]),
        is_active=bool(row["is_active"]),
    )


def lock_next_user(session: Session, *, worker_id: str) -> Optional[StrongestUserState]:
    stmt = text(
        f"""
        WITH candidate AS (
            SELECT su.user_id
            FROM strongest_users su
            WHERE su.is_active = true
              AND su.status = 'idle'
              AND (su.epoch_target = 0 OR su.epochs_completed < su.epoch_target)
              AND su.locked_by IS NULL
            ORDER BY su.epochs_completed ASC, su.updated_at ASC, su.user_id ASC
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        UPDATE strongest_users su
        SET status = 'training',
            locked_by = :worker_id,
            updated_at = NOW()
        FROM candidate c
        WHERE su.user_id = c.user_id
        RETURNING {_RETURN_COLUMNS}
        """
    )
    try:
        row = session.execute(stmt, {"worker_id": worker_id}).mappings().first()
        session.commit()
    except Exception:
        session.rollback()
        raise
    if row is None:
        return None
    return _state_from_row(row)


def lock_user(
    session: Session,
    *,
    user_id: str,
    worker_id: str,
) -> Optional[StrongestUserState]:
    stmt = text(
        f"""
        UPDATE strongest_users su
        SET status = 'training',
            locked_by = :worker_id,
            updated_at = NOW()
        WHERE su.user_id = :user_id
          AND su.is_active = true
          AND su.status = 'idle'
          AND (su.epoch_target = 0 OR su.epochs_completed < su.epoch_target)
          AND su.locked_by IS NULL
        RETURNING {_RETURN_COLUMNS}
        """
    )
    try:
        row = session.execute(
            stmt,
            {
                "user_id": user_id,
                "worker_id": worker_id,
            },
        ).mappings().first()
        session.commit()
    except Exception:
        session.rollback()
        raise
    if row is None:
        return None
    return _state_from_row(row)


def set_user_validating(
    session: Session,
    *,
    user_id: str,
    worker_id: str,
) -> StrongestUserState:
    stmt = text(
        f"""
        UPDATE strongest_users su
        SET status = 'validating',
            updated_at = NOW()
        WHERE su.user_id = :user_id
          AND su.locked_by = :worker_id
        RETURNING {_RETURN_COLUMNS}
        """
    )
    try:
        row = session.execute(
            stmt,
            {
                "user_id": user_id,
                "worker_id": worker_id,
            },
        ).mappings().first()
        session.commit()
    except Exception:
        session.rollback()
        raise

    if row is None:
        raise RuntimeError(
            f"Could not update status to validating for '{user_id}'; lock is not held by '{worker_id}'."
        )
    return _state_from_row(row)


def unlock_with_error(
    session: Session,
    *,
    user_id: str,
    worker_id: str,
    error_message: str,
) -> StrongestUserState:
    stmt = text(
        f"""
        UPDATE strongest_users su
        SET status = 'idle',
            locked_by = NULL,
            last_error = :error_message,
            updated_at = NOW()
        WHERE su.user_id = :user_id
          AND su.locked_by = :worker_id
        RETURNING {_RETURN_COLUMNS}
        """
    )
    try:
        row = session.execute(
            stmt,
            {
                "user_id": user_id,
                "worker_id": worker_id,
                "error_message": error_message,
            },
        ).mappings().first()
        session.commit()
    except Exception:
        session.rollback()
        raise
    if row is None:
        raise RuntimeError(
            f"Could not unlock user '{user_id}' after failure; lock may be missing."
        )
    return _state_from_row(row)


def complete_epoch_and_unlock(
    session: Session,
    *,
    user_id: str,
    worker_id: str,
    epoch_completed: int,
    val_metric: float,
    selected_lambda: float,
    early_stopping_patience: Optional[int],
    deactivation_reason: Optional[str] = None,
) -> EpochCompletion:
    if early_stopping_patience is not None and int(early_stopping_patience) < 1:
        raise RuntimeError("early_stopping_patience must be >= 1 when provided.")
    requested_reason: Optional[str] = None
    if deactivation_reason is not None:
        requested_reason = str(deactivation_reason).strip()
        if not requested_reason:
            raise RuntimeError("deactivation_reason must be non-empty when provided.")
    select_stmt = text(
        """
        SELECT
            su.user_id,
            su.bet_count,
            su.comment_count,
            su.epochs_completed,
            su.epoch_target,
            su.is_active,
            su.status,
            su.best_val_metric,
            su.best_epoch,
            su.best_lambda,
            su.last_error,
            su.locked_by,
            su.updated_at
        FROM strongest_users su
        WHERE su.user_id = :user_id
          AND su.locked_by = :worker_id
        FOR UPDATE
        """
    )
    update_stmt = text(
        f"""
        UPDATE strongest_users su
        SET epochs_completed = :epochs_completed,
            best_val_metric = :best_val_metric,
            best_epoch = :best_epoch,
            best_lambda = :best_lambda,
            is_active = :is_active,
            status = 'idle',
            locked_by = NULL,
            last_error = :last_error,
            updated_at = NOW()
        WHERE su.user_id = :user_id
          AND su.locked_by = :worker_id
        RETURNING {_RETURN_COLUMNS}
        """
    )
    try:
        row = session.execute(
            select_stmt,
            {"user_id": user_id, "worker_id": worker_id},
        ).mappings().first()
        if row is None:
            raise RuntimeError(
                f"Could not complete epoch for '{user_id}'; lock is not held by '{worker_id}'."
            )

        current_best = _optional_float(row.get("best_val_metric"))
        current_best_lambda = _optional_float(row.get("best_lambda"))
        would_improve = False
        if current_best is None:
            would_improve = True
        elif val_metric > current_best:
            would_improve = True
        elif abs(val_metric - current_best) <= 1e-12:
            if current_best_lambda is None or selected_lambda > current_best_lambda:
                would_improve = True
        improved = would_improve

        epochs_completed = int(epoch_completed)
        best_val_metric = float(val_metric) if improved else current_best
        best_epoch = int(epoch_completed) if improved else _optional_int(row.get("best_epoch"))
        best_lambda = float(selected_lambda) if improved else current_best_lambda
        epoch_target = int(row["epoch_target"])
        deactivated_by_epoch_target = epoch_target > 0 and epochs_completed >= epoch_target
        deactivated_by_early_stopping = (
            early_stopping_patience is not None
            and best_epoch is not None
            and epochs_completed > 0
            and (epochs_completed - best_epoch) >= int(early_stopping_patience)
        )
        deactivated_by_request = requested_reason is not None
        should_deactivate = (
            deactivated_by_epoch_target
            or deactivated_by_early_stopping
            or deactivated_by_request
        )
        is_active = bool(row["is_active"]) and not should_deactivate
        last_error: Optional[str] = None
        if not is_active:
            if deactivated_by_early_stopping:
                last_error = "early_stopping"
            elif deactivated_by_request:
                last_error = requested_reason
            elif deactivated_by_epoch_target:
                last_error = "epoch_target_reached"

        updated = session.execute(
            update_stmt,
            {
                "user_id": user_id,
                "worker_id": worker_id,
                "epochs_completed": epochs_completed,
                "best_val_metric": best_val_metric,
                "best_epoch": best_epoch,
                "best_lambda": best_lambda,
                "is_active": is_active,
                "last_error": last_error,
            },
        ).mappings().first()
        if updated is None:
            raise RuntimeError(
                f"Could not complete epoch for '{user_id}'; lock may have changed."
            )
        session.commit()
    except Exception:
        session.rollback()
        raise
    return EpochCompletion(state=_state_from_row(updated), improved=improved)


__all__ = [
    "EpochCompletion",
    "StrongestUserState",
    "UserActivitySnapshot",
    "count_available_users",
    "complete_epoch_and_unlock",
    "deactivate_ineligible_user",
    "get_user_activity_snapshot",
    "list_active_user_ids",
    "lock_next_user",
    "lock_user",
    "set_user_validating",
    "unlock_with_error",
]
