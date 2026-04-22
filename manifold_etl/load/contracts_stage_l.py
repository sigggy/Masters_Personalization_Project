"""Minimal Postgres loader for staging contract tables."""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Engine

from manifold_common.schemas import StageContractClean, StageContractRaw

logger = logging.getLogger(__name__)

STAGE_CONTRACT_CLEAN_TABLE = StageContractClean.__table__
STAGE_CONTRACT_RAW_TABLE = StageContractRaw.__table__


class StageContractsLoader:
    """Insert raw and clean contract records into stage schema."""

    def __init__(self, uri: str, *, echo: bool = False) -> None:
        for table in (STAGE_CONTRACT_RAW_TABLE, STAGE_CONTRACT_CLEAN_TABLE):
            if table.schema != "stage":
                raise RuntimeError(
                    "StageContractsLoader requires schema-qualified stage tables. "
                    f"Got {table.fullname!r}."
                )
        self.engine: Engine = create_engine(uri, echo=echo, future=True)
        logger.debug("Connected to Postgres at %s", uri)

    def insert_contracts_raw(self, records: Sequence[Mapping]) -> int:
        """Insert raw contract payloads into stage.contracts_raw."""
        return self._insert(
            STAGE_CONTRACT_RAW_TABLE, records, table_name="stage.contracts_raw"
        )

    def insert_contracts_clean(self, records: Sequence[Mapping]) -> int:
        """Insert cleaned contract records into stage.contracts_clean."""
        return self._insert(
            STAGE_CONTRACT_CLEAN_TABLE, records, table_name="stage.contracts_clean"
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
