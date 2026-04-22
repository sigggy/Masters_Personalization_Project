"""Minimal Postgres loader for user tables."""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine

from manifold_common.schemas import Base, UserClean, UserRaw

logger = logging.getLogger(__name__)

USER_CLEAN_TABLE = UserClean.__table__
USER_RAW_TABLE = UserRaw.__table__


class PostgresLoader:
    """Upsert raw and clean user records into PostgreSQL."""

    def __init__(self, uri: str, *, echo: bool = False) -> None:
        self.engine: Engine = create_engine(uri, echo=echo, future=True)
        logger.debug("Connected to Postgres at %s", uri)

    def ensure_schema(self) -> None:
        """Create user tables if they do not exist."""
        Base.metadata.create_all(self.engine, checkfirst=True)

    def upsert_users_clean(self, records: Sequence[Mapping]) -> int:
        """Upsert cleaned user records."""
        return self._upsert(USER_CLEAN_TABLE, records, table_name="users_clean")

    def upsert_users_raw(self, records: Sequence[Mapping]) -> int:
        """Upsert raw user payloads."""
        return self._upsert(USER_RAW_TABLE, records, table_name="users_raw")

    def _upsert(self, table, records: Sequence[Mapping], *, table_name: str) -> int:
        if not records:
            return 0

        stmt = insert(table).values(records)
        stmt = stmt.on_conflict_do_update(
            index_elements=[table.c.id],
            set_={
                column.name: getattr(stmt.excluded, column.name)
                for column in table.columns
                if column.name != "id"
            },
        )

        with self.engine.begin() as conn:
            result = conn.execute(stmt)

        rowcount = result.rowcount or len(records)
        logger.info("Upserted %s rows into %s", rowcount, table_name)
        return rowcount
