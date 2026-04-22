"""One-off script to load historical comment data from a JSON dump into Postgres."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from decimal import Decimal
from typing import Iterable, Iterator, List, Mapping, Sequence

try:
    import ijson
except ImportError as exc:  # pragma: no cover - ensures clear failure message
    raise SystemExit(
        "ijson is required to stream large JSON dumps. Install it with `pip install ijson`."
    ) from exc
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine

try:
    from .. import config
except ImportError:  # pragma: no cover - allows running as a script
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.append(str(repo_root))
    sys.path.append(str(repo_root / "manifold_etl"))
    import config  # type: ignore

from manifold_common.models import CommentClean as CommentCleanModel
from manifold_common.schemas.comments_s import Base as CommentsBase
from manifold_common.schemas.comments_s import CommentClean as CommentCleanTableModel
from manifold_common.schemas.comments_s import CommentRaw as CommentRawTableModel

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill historical comment data from a JSON dump."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to the JSON file containing comment records.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Number of records to process per database batch.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ...).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and validate the data without writing to the database.",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def iter_comment_payloads(path: Path) -> Iterator[Mapping]:
    with path.open("rb") as handle:
        for item in ijson.items(handle, "item"):
            if not isinstance(item, Mapping):
                logger.warning("Skipping non-object entry in %s: %s", path, item)
                continue
            yield item


def chunked(iterable: Iterable, size: int) -> Iterator[List]:
    chunk: List = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return float(value)
    return value


def normalize_comments(
    raw_items: Sequence[Mapping],
    *,
    collected_at: datetime,
) -> List[Mapping]:
    normalized: List[Mapping] = []
    for raw in raw_items:
        try:
            clean = CommentCleanModel.from_payload(dict(raw), collected_at=collected_at)
        except Exception as exc:
            logger.warning("Skipping invalid comment payload %s: %s", raw.get("id"), exc)
            continue
        normalized.append(clean.to_db_dict())
    return normalized


def prepare_raw_comments(
    raw_items: Sequence[Mapping],
    *,
    collected_at: datetime,
) -> List[Mapping]:
    records: List[Mapping] = []
    for raw in raw_items:
        data = dict(raw)
        comment_id = data.get("id")
        if not comment_id:
            logger.warning("Skipping raw comment without id: %s", raw)
            continue
        payload = _json_safe(data)
        records.append(
            {
                "id": str(comment_id),
                "payload": payload,
                "collected_at": collected_at,
            }
        )
    return records


def get_engine() -> Engine:
    if not config.POSTGRES_URI:
        raise SystemExit(
            "POSTGRES_URI must be set (either via environment variable or .env file)."
        )
    return create_engine(config.POSTGRES_URI, future=True)


def ensure_schema(engine: Engine) -> None:
    CommentsBase.metadata.create_all(engine, checkfirst=True)


def upsert_comments_clean(engine: Engine, records: Sequence[Mapping]) -> int:
    if not records:
        return 0

    table = CommentCleanTableModel.__table__
    stmt = insert(table).values(records)
    stmt = stmt.on_conflict_do_update(
        index_elements=[table.c.id],
        set_={
            column.name: getattr(stmt.excluded, column.name)
            for column in table.columns
            if column.name != "id"
        },
    )
    with engine.begin() as conn:
        result = conn.execute(stmt)
    return result.rowcount or len(records)


def upsert_comments_raw(engine: Engine, records: Sequence[Mapping]) -> int:
    if not records:
        return 0

    table = CommentRawTableModel.__table__
    stmt = insert(table).values(records)
    stmt = stmt.on_conflict_do_update(
        index_elements=[table.c.id],
        set_={
            column.name: getattr(stmt.excluded, column.name)
            for column in table.columns
            if column.name != "id"
        },
    )
    with engine.begin() as conn:
        result = conn.execute(stmt)
    return result.rowcount or len(records)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    if not args.source.exists():
        raise SystemExit(f"Source file not found: {args.source}")
    if args.chunk_size <= 0:
        raise SystemExit("chunk-size must be positive.")

    logger.info("Reading comment dump from %s", args.source)
    collected_at = datetime.now(timezone.utc)

    total_raw = total_clean = total_raw_written = total_clean_written = 0
    engine: Engine | None = None

    if not args.dry_run:
        engine = get_engine()
        ensure_schema(engine)

    for raw_chunk in chunked(iter_comment_payloads(args.source), args.chunk_size):
        total_raw += len(raw_chunk)
        raw_records = prepare_raw_comments(raw_chunk, collected_at=collected_at)
        clean_records = normalize_comments(raw_chunk, collected_at=collected_at)
        total_clean += len(clean_records)

        if args.dry_run:
            continue

        assert engine is not None  # for type checkers
        raw_written = upsert_comments_raw(engine, raw_records)
        clean_written = upsert_comments_clean(engine, clean_records)
        total_raw_written += raw_written
        total_clean_written += clean_written
        logger.info(
            "Processed chunk: raw=%s (written=%s), clean=%s (written=%s) "
            "(totals raw=%s, raw_written=%s, clean=%s, clean_written=%s)",
            len(raw_chunk),
            raw_written,
            len(clean_records),
            clean_written,
            total_raw,
            total_raw_written,
            total_clean,
            total_clean_written,
        )

    logger.info(
        "Completed backfill. raw=%s (written=%s), clean=%s (written=%s)%s",
        total_raw,
        total_raw_written,
        total_clean,
        total_clean_written,
        " (dry-run)" if args.dry_run else "",
    )


if __name__ == "__main__":
    main()
