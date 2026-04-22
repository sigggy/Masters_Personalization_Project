"""Create a snapshot schema of the public tables for rollback safety."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

from sqlalchemy import create_engine, text

from manifold_etl import config

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a snapshot schema of public tables and sequences.",
    )
    parser.add_argument(
        "--schema-name",
        default=None,
        help="Optional snapshot schema name (default: public_snapshot_YYYYMMDD_HHMMSS).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ...).",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def quote_ident(identifier: str) -> str:
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def snapshot_schema_name(explicit: str | None) -> str:
    if explicit:
        return explicit
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"public_snapshot_{timestamp}"


def get_engine():
    if not config.POSTGRES_URI:
        raise SystemExit(
            "POSTGRES_URI must be set (either via environment variable or .env file)."
        )
    return create_engine(config.POSTGRES_URI, future=True)


def fetch_public_tables(conn) -> list[str]:
    result = conn.execute(
        text(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """
        )
    )
    return [row[0] for row in result]


def fetch_public_sequences(conn) -> list[dict]:
    result = conn.execute(
        text(
            """
            SELECT
                sequencename,
                increment_by,
                min_value,
                max_value,
                start_value,
                cache_size,
                cycle
            FROM pg_sequences
            WHERE schemaname = 'public'
            ORDER BY sequencename
            """
        )
    )
    return [dict(row._mapping) for row in result]


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    snapshot_schema = snapshot_schema_name(args.schema_name)
    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {quote_ident(snapshot_schema)}"))

        tables = fetch_public_tables(conn)
        logger.info("Found %s public tables to snapshot.", len(tables))

        for table in tables:
            src = f"{quote_ident('public')}.{quote_ident(table)}"
            dst = f"{quote_ident(snapshot_schema)}.{quote_ident(table)}"
            logger.info("Snapshotting table %s -> %s", src, dst)
            conn.execute(
                text(
                    f"CREATE TABLE {dst} (LIKE {src} INCLUDING ALL INCLUDING INDEXES)"
                )
            )
            conn.execute(text(f"INSERT INTO {dst} SELECT * FROM {src}"))

        sequences = fetch_public_sequences(conn)
        logger.info("Found %s public sequences to snapshot.", len(sequences))

        for seq in sequences:
            seq_name = seq["sequencename"]
            seq_src = f"{quote_ident('public')}.{quote_ident(seq_name)}"
            seq_dst = f"{quote_ident(snapshot_schema)}.{quote_ident(seq_name)}"
            logger.info("Snapshotting sequence %s -> %s", seq_src, seq_dst)
            conn.execute(
                text(
                    f"""
                    CREATE SEQUENCE {seq_dst}
                    INCREMENT BY {seq['increment_by']}
                    MINVALUE {seq['min_value']}
                    MAXVALUE {seq['max_value']}
                    START WITH {seq['start_value']}
                    CACHE {seq['cache_size']}
                    {'CYCLE' if seq['cycle'] else 'NO CYCLE'}
                    """
                )
            )
            last_value_row = conn.execute(
                text(f"SELECT last_value, is_called FROM {seq_src}")
            ).first()
            if last_value_row:
                last_value, is_called = last_value_row
                conn.execute(
                    text(
                        "SELECT setval(:seq, :value, :is_called)"
                    ),
                    {
                        "seq": f"{snapshot_schema}.{seq_name}",
                        "value": last_value,
                        "is_called": is_called,
                    },
                )

    logger.info("Snapshot complete: schema %s", snapshot_schema)


if __name__ == "__main__":
    main()
