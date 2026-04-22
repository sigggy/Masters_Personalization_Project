"""Minimal Postgres loader for staging user tables."""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Engine

from manifold_common.schemas import StageUserClean, StageUserRaw

logger = logging.getLogger(__name__)

STAGE_USER_CLEAN_TABLE = StageUserClean.__table__
STAGE_USER_RAW_TABLE = StageUserRaw.__table__


class StagePostgresLoader:
    """Insert raw and clean user records into stage schema."""

    def __init__(self, uri: str, *, echo: bool = False) -> None:
        for table in (STAGE_USER_RAW_TABLE, STAGE_USER_CLEAN_TABLE):
            if table.schema != "stage":
                raise RuntimeError(
                    "StagePostgresLoader requires schema-qualified stage tables. "
                    f"Got {table.fullname!r}."
                )
        self.engine: Engine = create_engine(uri, echo=echo, future=True)
        logger.debug("Connected to Postgres at %s", uri)

    def insert_users_clean(self, records: Sequence[Mapping]) -> int:
        """Insert cleaned user records into stage.users_clean."""
        return self._insert(
            STAGE_USER_CLEAN_TABLE, records, table_name="stage.users_clean"
        )

    def insert_users_raw(self, records: Sequence[Mapping]) -> int:
        """Insert raw user payloads into stage.users_raw."""
        return self._insert(STAGE_USER_RAW_TABLE, records, table_name="stage.users_raw")

    def _insert(self, table, records: Sequence[Mapping], *, table_name: str) -> int:
        if not records:
            return 0

        stmt = insert(table).values(records)
        with self.engine.begin() as conn:
            result = conn.execute(stmt)

        rowcount = result.rowcount or len(records)
        logger.info("Inserted %s rows into %s", rowcount, table_name)
        return rowcount
