"""Database session management for the FastAPI service."""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from .config import get_settings

_settings = get_settings()

_engine = create_engine(
    _settings.postgres_uri,
    pool_pre_ping=True,
    future=True,
)
_SessionLocal = sessionmaker(
    bind=_engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


def get_session() -> Iterator[Session]:
    """FastAPI dependency that yields a database session."""
    session: Session = _SessionLocal()
    try:
        yield session
    finally:
        session.close()


__all__ = ["get_session"]
