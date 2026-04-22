from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from .config import AgentApiConfig


@dataclass
class Database:
    engine: any # type: ignore
    session_factory: sessionmaker

    @classmethod
    def from_config(cls, config: AgentApiConfig) -> "Database":
        engine = create_engine(
            config.postgres_uri,
            pool_size=config.pool_size,
            max_overflow=config.max_overflow,
            pool_timeout=config.pool_timeout_s,
            pool_pre_ping=True,
        )
        session_factory = sessionmaker(bind=engine, expire_on_commit=False, class_=Session)
        return cls(engine=engine, session_factory=session_factory)

    def session(self) -> Session:
        return self.session_factory()


def apply_statement_timeout(session: Session, *, timeout_ms: int) -> None:
    if timeout_ms <= 0:
        return
    session.execute(text("SET LOCAL statement_timeout = :timeout_ms"), {"timeout_ms": timeout_ms})
