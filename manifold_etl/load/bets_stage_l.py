"""Minimal Postgres loader for staging bet tables."""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Engine

from manifold_common.schemas import StageBetClean, StageBetRaw

logger = logging.getLogger(__name__)

STAGE_BET_CLEAN_TABLE = StageBetClean.__table__
STAGE_BET_RAW_TABLE = StageBetRaw.__table__


class StageBetsLoader:
    """Insert raw and clean bet records into stage schema."""

    def __init__(self, uri: str, *, echo: bool = False) -> None:
        for table in (STAGE_BET_RAW_TABLE, STAGE_BET_CLEAN_TABLE):
            if table.schema != "stage":
                raise RuntimeError(
                    "StageBetsLoader requires schema-qualified stage tables. "
                    f"Got {table.fullname!r}."
                )
        self.engine: Engine = create_engine(uri, echo=echo, future=True)
        logger.debug("Connected to Postgres at %s", uri)

    def insert_bets_raw(self, records: Sequence[Mapping]) -> int:
        """Insert raw bet payloads into stage.bets_raw."""
        return self._insert(STAGE_BET_RAW_TABLE, records, table_name="stage.bets_raw")

    def insert_bets_clean(self, records: Sequence[Mapping]) -> int:
        """Insert cleaned bet records into stage.bets_clean."""
        return self._insert(
            STAGE_BET_CLEAN_TABLE, records, table_name="stage.bets_clean"
        )

    def _insert(self, table, records: Sequence[Mapping], *, table_name: str) -> int:
        if not records:
            return 0

        stmt = insert(table).values(records)
        with self.engine.begin() as conn:
            result = conn.execute(stmt)

        rowcount = result.rowcount or len(records)
        logger.info("Inserted %s rows into %s", rowcount, table_name)
        return rowcount
