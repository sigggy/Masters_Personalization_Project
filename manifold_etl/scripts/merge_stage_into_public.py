"""Merge staged data into public tables (insert-only)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import logging
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from manifold_etl import config

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Insert staged records into public tables (no updates).",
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


def get_engine():
    if not config.POSTGRES_URI:
        raise SystemExit(
            "POSTGRES_URI must be set (either via environment variable or .env file)."
        )
    return create_engine(config.POSTGRES_URI, future=True)


def quote_ident(identifier: str) -> str:
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def best_effort_insert(
    conn: Connection,
    *,
    table: str,
    key_cols: list[str],
    stage_schema: str = "stage",
    public_schema: str = "public",
    source_filter_sql: str | None = None,
    params: dict[str, Any] | None = None,
) -> int:
    # Fetch target/public columns in target order.
    tgt_cols = [
        r[0]
        for r in conn.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = :schema AND table_name = :table
                ORDER BY ordinal_position
                """
            ),
            {"schema": public_schema, "table": table},
        )
    ]

    # Fetch stage columns.
    stg_cols = {
        r[0]
        for r in conn.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = :schema AND table_name = :table
                """
            ),
            {"schema": stage_schema, "table": table},
        )
    }

    common = [c for c in tgt_cols if c in stg_cols]
    if not common:
        raise RuntimeError(
            f"No common columns between {stage_schema}.{table} and {public_schema}.{table}"
        )

    missing_keys = [k for k in key_cols if k not in common]
    if missing_keys:
        raise RuntimeError(
            f"Missing key columns {missing_keys} between {stage_schema}.{table} and {public_schema}.{table}"
        )

    cols_sql = ", ".join(quote_ident(c) for c in common)
    sel_sql = ", ".join(f"s.{quote_ident(c)}" for c in common)
    where_sql = " AND ".join([f"p.{quote_ident(k)} = s.{quote_ident(k)}" for k in key_cols])

    preconditions = []
    if source_filter_sql:
        preconditions.append(f"({source_filter_sql})")
    preconditions.append(
        f"NOT EXISTS (SELECT 1 FROM {quote_ident(public_schema)}.{quote_ident(table)} p WHERE {where_sql})"
    )
    preconditions_sql = " AND ".join(preconditions)

    sql = f"""
    INSERT INTO {quote_ident(public_schema)}.{quote_ident(table)} ({cols_sql})
    SELECT {sel_sql}
    FROM {quote_ident(stage_schema)}.{quote_ident(table)} s
    WHERE {preconditions_sql}
    """

    result = conn.execute(text(sql), params or {})
    return result.rowcount or 0


def best_effort_insert_on_conflict_do_nothing(
    conn: Connection,
    *,
    table: str,
    conflict_cols: list[str],
    stage_schema: str = "stage",
    public_schema: str = "public",
    source_filter_sql: str | None = None,
    dedupe_on: str | None = None,
    dedupe_order_sql: str | None = None,
    params: dict[str, Any] | None = None,
) -> int:
    # Fetch target/public columns in target order.
    tgt_cols = [
        r[0]
        for r in conn.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = :schema AND table_name = :table
                ORDER BY ordinal_position
                """
            ),
            {"schema": public_schema, "table": table},
        )
    ]

    # Fetch stage columns.
    stg_cols = {
        r[0]
        for r in conn.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = :schema AND table_name = :table
                """
            ),
            {"schema": stage_schema, "table": table},
        )
    }

    common = [c for c in tgt_cols if c in stg_cols]
    if not common:
        raise RuntimeError(
            f"No common columns between {stage_schema}.{table} and {public_schema}.{table}"
        )

    missing_conflict = [c for c in conflict_cols if c not in common]
    if missing_conflict:
        raise RuntimeError(
            f"Missing conflict columns {missing_conflict} between {stage_schema}.{table} and {public_schema}.{table}"
        )

    cols_sql = ", ".join(quote_ident(c) for c in common)
    sel_sql = ", ".join(f"s.{quote_ident(c)}" for c in common)
    conflict_sql = ", ".join(quote_ident(c) for c in conflict_cols)

    filter_sql = source_filter_sql if source_filter_sql else "TRUE"

    from_sql = f"FROM {quote_ident(stage_schema)}.{quote_ident(table)} s"
    where_sql = f"WHERE ({filter_sql})"

    if dedupe_on:
        dedupe_order = dedupe_order_sql or f"s.{quote_ident(dedupe_on)} DESC"
        from_sql = (
            f"FROM ("
            f"  SELECT s.*, ROW_NUMBER() OVER (PARTITION BY s.{quote_ident(dedupe_on)} ORDER BY {dedupe_order}) AS _rn"
            f"  FROM {quote_ident(stage_schema)}.{quote_ident(table)} s"
            f"  WHERE ({filter_sql})"
            f") s"
        )
        where_sql = "WHERE s._rn = 1"

    sql = f"""
    INSERT INTO {quote_ident(public_schema)}.{quote_ident(table)} ({cols_sql})
    SELECT {sel_sql}
    {from_sql}
    {where_sql}
    ON CONFLICT ({conflict_sql}) DO NOTHING
    """

    result = conn.execute(text(sql), params or {})
    return result.rowcount or 0


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    def run_transaction(action: Callable[[Connection], int | None]) -> int | None:
        engine = get_engine()
        try:
            with engine.begin() as conn:
                return action(conn)
        finally:
            engine.dispose()

    inserted = run_transaction(
        lambda conn: best_effort_insert(
            conn, table="contracts_clean", key_cols=["id"]
        )
    )
    logger.info("Inserted %s rows into contracts_clean.", inserted)

    inserted = run_transaction(
        lambda conn: best_effort_insert(
            conn, table="contract_answers", key_cols=["answer_id"]
        )
    )
    logger.info("Inserted %s rows into contract_answers.", inserted)

    inserted = run_transaction(
        lambda conn: best_effort_insert(
            conn,
            table="users_clean",
            key_cols=["id"],
            source_filter_sql=(
                "EXISTS (SELECT 1 FROM stage.strong_users su WHERE su.user_id = s.id)"
            ),
        )
    )
    logger.info("Inserted %s rows into users_clean (strong users only).", inserted)

    inserted = run_transaction(
        lambda conn: best_effort_insert_on_conflict_do_nothing(
            conn,
            table="bets_clean",
            conflict_cols=["id"],
            source_filter_sql=(
                "EXISTS (SELECT 1 FROM stage.strong_users su WHERE su.user_id = s.user_id)"
            ),
            dedupe_on="id",
            dedupe_order_sql="s.stage_row_id DESC",
        )
    )
    logger.info(
        "Inserted %s rows into bets_clean (strong users only, ON CONFLICT DO NOTHING).",
        inserted,
    )

    inserted = run_transaction(
        lambda conn: best_effort_insert(
            conn,
            table="comments_clean",
            key_cols=["id"],
            source_filter_sql=(
                "EXISTS (SELECT 1 FROM stage.strong_users su WHERE su.user_id = s.user_id)"
            ),
        )
    )
    logger.info(
        "Inserted %s rows into comments_clean (strong users only).", inserted
    )

    inserted = run_transaction(
        lambda conn: best_effort_insert_on_conflict_do_nothing(
            conn,
            table="bet_embeddings",
            conflict_cols=["bet_id"],
            source_filter_sql=(
                "EXISTS (SELECT 1 FROM stage.strong_users su WHERE su.user_id = s.user_id) "
                "AND EXISTS (SELECT 1 FROM public.bets_clean b WHERE b.id = s.bet_id)"
            ),
            dedupe_on="bet_id",
            dedupe_order_sql="s.embedded_at DESC",
        )
    )
    logger.info(
        "Inserted %s rows into bet_embeddings (strong users only, ON CONFLICT DO NOTHING).",
        inserted,
    )

    inserted = run_transaction(
        lambda conn: best_effort_insert(
            conn,
            table="comment_embeddings",
            key_cols=["comment_id"],
            source_filter_sql=(
                "EXISTS ("
                "  SELECT 1 FROM stage.comments_clean sc "
                "  JOIN stage.strong_users su ON su.user_id = sc.user_id "
                "  WHERE sc.id = s.comment_id"
                ") "
                "AND EXISTS (SELECT 1 FROM public.comments_clean c WHERE c.id = s.comment_id)"
            ),
        )
    )
    logger.info(
        "Inserted %s rows into comment_embeddings (strong users only).", inserted
    )

    def refresh_public_strong_users(conn: Connection) -> int:
        conn.execute(text("SELECT refresh_strong_users();"))
        return 0

    run_transaction(refresh_public_strong_users)
    logger.info("Refreshed public strong_users.")


if __name__ == "__main__":
    main()
