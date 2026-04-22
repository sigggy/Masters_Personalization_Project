"""Minimal Postgres loader for staging comment tables."""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Engine

from manifold_common.schemas import StageCommentClean, StageCommentRaw

logger = logging.getLogger(__name__)

STAGE_COMMENT_CLEAN_TABLE = StageCommentClean.__table__
STAGE_COMMENT_RAW_TABLE = StageCommentRaw.__table__


class StageCommentsLoader:
    """Insert raw and clean comment records into stage schema."""

    def __init__(self, uri: str, *, echo: bool = False) -> None:
        for table in (STAGE_COMMENT_RAW_TABLE, STAGE_COMMENT_CLEAN_TABLE):
            if table.schema != "stage":
                raise RuntimeError(
                    "StageCommentsLoader requires schema-qualified stage tables. "
                    f"Got {table.fullname!r}."
                )
        self.engine: Engine = create_engine(uri, echo=echo, future=True)
        logger.debug("Connected to Postgres at %s", uri)

    def insert_comments_raw(self, records: Sequence[Mapping]) -> int:
        """Insert raw comment payloads into stage.comments_raw."""
        return self._insert(
            STAGE_COMMENT_RAW_TABLE, records, table_name="stage.comments_raw"
        )

    def insert_comments_clean(self, records: Sequence[Mapping]) -> int:
        """Insert cleaned comment records into stage.comments_clean."""
        return self._insert(
            STAGE_COMMENT_CLEAN_TABLE, records, table_name="stage.comments_clean"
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
