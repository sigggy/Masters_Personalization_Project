"""Populate stage.contract_answers using existing stage.contracts_raw payloads."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from collections import OrderedDict
from typing import Iterator, List, Mapping, Sequence

from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

try:
    from .. import config
except ImportError:  # pragma: no cover - allows running as a script
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.append(str(repo_root))
    sys.path.append(str(repo_root / "manifold_etl"))
    import config  # type: ignore

from manifold_common.models import ContractAnswer as ContractAnswerModel
from manifold_common.schemas.stage_contract_answers_s import StageContractAnswer as ContractAnswerTable
from manifold_common.schemas.stage_contracts_s import StageContractRaw as ContractRawTable

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate stage.contract_answers from stored stage.contracts_raw payloads.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Number of raw contracts to load per batch.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of contracts to process.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ...).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and report without writing any rows.",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def get_engine() -> Engine:
    if not config.POSTGRES_URI:
        raise SystemExit(
            "POSTGRES_URI must be set (either via environment variable or .env file)."
        )
    return create_engine(config.POSTGRES_URI, future=True)


def ensure_schema(engine: Engine) -> None:
    # Ensure stage schema objects exist (stage.contracts_raw + stage.contract_answers)
    ContractRawTable.__table__.create(engine, checkfirst=True)
    ContractAnswerTable.__table__.create(engine, checkfirst=True)


def stream_contracts(
    session: Session,
    *,
    chunk_size: int,
    limit: int | None,
) -> Iterator[Sequence[ContractRawTable]]:
    stmt = select(ContractRawTable).order_by(ContractRawTable.id)
    execution = stmt.execution_options(stream_results=True, yield_per=chunk_size)

    chunk: List[ContractRawTable] = []
    seen = 0

    result = session.execute(execution)
    try:
        for record in result.scalars():
            chunk.append(record)
            seen += 1

            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []

            if limit is not None and seen >= limit:
                break
    finally:
        result.close()

    if chunk:
        yield chunk


def _safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_datetime(ms_value) -> datetime | None:
    if ms_value in (None, 0):
        return None
    try:
        return datetime.fromtimestamp(ms_value / 1000, tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


def extract_answers(raw_contracts: Sequence[ContractRawTable]) -> List[Mapping]:
    records: "OrderedDict[str, Mapping]" = OrderedDict()

    for contract in raw_contracts:
        payload = contract.payload or {}
        contract_id = payload.get("id")
        if not contract_id:
            continue

        outcome_type = payload.get("outcomeType")
        answers = payload.get("answers")

        # Multiple-choice / numeric answers provided in payload
        if isinstance(answers, list):
            for index, answer in enumerate(answers):
                answer_id = answer.get("id") or f"{contract_id}_{index}"
                text = answer.get("text")
                if not answer_id or not text:
                    continue

                model = ContractAnswerModel(
                    answer_id=str(answer_id),
                    contract_id=str(contract_id),
                    answer_index=answer.get("index", index),
                    text=str(text),
                    prob=_safe_float(answer.get("prob")),
                    pool_yes=_safe_float(answer.get("poolYes")),
                    pool_no=_safe_float(answer.get("poolNo")),
                    is_other=answer.get("isOther"),
                    created_time=_safe_datetime(answer.get("createdTime")),
                    total_liquidity=_safe_float(answer.get("totalLiquidity")),
                    source="from_payload",
                )
                records[str(answer_id)] = model.to_db_dict()

        # Binary contracts → synthesize YES/NO outcomes
        elif outcome_type == "BINARY":
            prob = _safe_float(payload.get("prob"))
            yes_model = ContractAnswerModel(
                answer_id=f"{contract_id}_YES",
                contract_id=str(contract_id),
                answer_index=0,
                text="YES",
                prob=prob,
                source="synthetic_binary",
            )
            no_prob = (1 - prob) if prob is not None else None
            no_model = ContractAnswerModel(
                answer_id=f"{contract_id}_NO",
                contract_id=str(contract_id),
                answer_index=1,
                text="NO",
                prob=no_prob,
                source="synthetic_binary",
            )
            records[yes_model.answer_id] = yes_model.to_db_dict()
            records[no_model.answer_id] = no_model.to_db_dict()

    return list(records.values())


def upsert_contract_answers(engine: Engine, records: Sequence[Mapping]) -> int:
    if not records:
        return 0

    table = ContractAnswerTable.__table__
    stmt = insert(table).values(records)
    stmt = stmt.on_conflict_do_update(
        index_elements=[table.c.answer_id],
        set_={
            column.name: getattr(stmt.excluded, column.name)
            for column in table.columns
            if column.name != "answer_id"
        },
    )
    with engine.begin() as conn:
        result = conn.execute(stmt)
    return result.rowcount or len(records)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    engine = get_engine()
    ensure_schema(engine)

    total_contracts = 0
    total_answers = 0
    total_written = 0

    with Session(engine) as session:
        for batch in stream_contracts(
            session,
            chunk_size=args.chunk_size,
            limit=args.limit,
        ):
            answer_records = extract_answers(batch)
            written = 0
            if not args.dry_run:
                written = upsert_contract_answers(engine, answer_records)

            total_contracts += len(batch)
            total_answers += len(answer_records)
            total_written += written

            logger.info(
                "Processed contracts=%s, answers=%s, written=%s "
                "(cumulative contracts=%s answers=%s written=%s)",
                len(batch),
                len(answer_records),
                written,
                total_contracts,
                total_answers,
                total_written,
            )


if __name__ == "__main__":
    main()
