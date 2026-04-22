"""Command-line entry point for running ETL modes."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

from manifold_etl import config
from manifold_etl.extract.bets_e import stream_bet_pages
from manifold_etl.extract.comments_e import stream_comment_pages
from manifold_etl.extract.contracts_e import stream_contract_pages
from manifold_etl.extract.users_e import stream_users
from manifold_etl.load.bets_stage_l import StageBetsLoader
from manifold_etl.load.comments_stage_l import StageCommentsLoader
from manifold_etl.load.contracts_stage_l import StageContractsLoader
from manifold_etl.load.users_stage_l import StagePostgresLoader
from manifold_etl.manifold import ManifoldClient
from manifold_etl.transform.normalize_bets import normalize_bets, prepare_raw_bets
from manifold_etl.transform.normalize_comments import (
    normalize_comments,
    prepare_raw_comments,
)
from manifold_etl.transform.normalize_contracts import (
    normalize_contracts,
    prepare_raw_contracts,
)
from manifold_etl.transform.normalize import normalize_user, prepare_records
from sqlalchemy import text

logger = logging.getLogger(__name__)
USERS_ENDPOINT = "GET /v0/users"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Manifold ETL modes.")
    parser.add_argument(
        "-m",
        "--mode",
        required=True,
        choices=["users", "bets", "contracts", "comments"],
        help="Select which pipeline mode to run.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ...).",
    )
    return parser.parse_args()


def configure_logging(level: str, *, mode: str) -> None:
    log_dir = config.LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    log_file = log_dir / f"{mode}_{timestamp}.log"

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    logging.getLogger(__name__).info("Logging to %s and stdout", log_file)


def chunked(iterable: Iterable[Dict], size: int) -> Iterator[List[Dict]]:
    batch: List[Dict] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def parse_iso_datetime(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _convert_ms(value: Optional[int | float]) -> Optional[datetime]:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


def _extract_created_ms(value: object) -> Optional[int]:
    if isinstance(value, (int, float)):
        return int(value)
    return None


def should_include_user(
    user: Mapping,
    *,
    created_since: datetime,
) -> bool:
    created_time = _convert_ms(user.get("createdTime"))
    return bool(created_time and created_time >= created_since)


def build_raw_records(
    users: Sequence[Mapping],
    fetched_at: datetime,
    *,
    endpoint: str,
) -> List[Dict]:
    raw_records: List[Dict] = []
    for user in users:
        user_id = user.get("id")
        if not user_id:
            logger.warning("Skipping user without an id in raw payload: %s", user)
            continue
        raw_records.append(
            {
                "id": user_id,
                "payload": user,
                "fetched_at": fetched_at,
                "endpoint": endpoint,
            }
        )
    return raw_records


def run_users_mode() -> None:
    postgres_uri = config.POSTGRES_URI
    if not postgres_uri:
        raise SystemExit(
            "Postgres connection string required. Set the POSTGRES_URI environment variable."
        )

    try:
        created_since = parse_iso_datetime(config.USER_CREATED_SINCE)
    except ValueError as exc:
        raise SystemExit(f"Invalid USER_CREATED_SINCE value: {exc}") from exc

    loader = StagePostgresLoader(postgres_uri)

    logger.info(
        "Staging users with createdTime >= %s",
        created_since.isoformat(),
    )

    total_seen = 0
    total_kept = 0
    with ManifoldClient() as client:
        user_stream = stream_users(
            client,
            page_size=config.USER_PAGE_SIZE,
        )
        for batch in chunked(user_stream, config.USER_BATCH_SIZE):
            total_seen += len(batch)
            filtered_batch = [
                user
                for user in batch
                if should_include_user(
                    user,
                    created_since=created_since,
                )
            ]
            skipped = len(batch) - len(filtered_batch)
            if skipped:
                logger.info("Skipped %s users before %s", skipped, created_since.date())
            if not filtered_batch:
                continue

            collected_at = datetime.now(timezone.utc)
            raw_records = build_raw_records(
                filtered_batch, collected_at, endpoint=USERS_ENDPOINT
            )
            clean_records = prepare_records(
                filtered_batch, normalize_user, collected_at=collected_at
            )

            if raw_records:
                loader.insert_users_raw(raw_records)
            if clean_records:
                loader.insert_users_clean(clean_records)

            total_kept += len(filtered_batch)
            logger.info("Processed %s staged users so far", total_kept)

    logger.info(
        "Users mode complete. Total users seen: %s; staged: %s",
        total_seen,
        total_kept,
    )


def run_bets_mode() -> None:
    postgres_uri = config.POSTGRES_URI
    if not postgres_uri:
        raise SystemExit(
            "Postgres connection string required. Set the POSTGRES_URI environment variable."
        )

    try:
        created_since = parse_iso_datetime(config.BET_CREATED_SINCE)
    except ValueError as exc:
        raise SystemExit(f"Invalid BET_CREATED_SINCE value: {exc}") from exc

    cutoff_ms = int(created_since.timestamp() * 1000)
    loader = StageBetsLoader(postgres_uri)
    collected_at = datetime.now(timezone.utc)

    logger.info(
        "Staging bets with createdTime >= %s (cutoff_ms=%s)",
        created_since.isoformat(),
        cutoff_ms,
    )

    totals = {
        "pages": 0,
        "fetched": 0,
        "staged_raw": 0,
        "staged_clean": 0,
    }
    last_cursor: Optional[str] = config.BET_START_BEFORE

    with ManifoldClient() as client:
        page_stream = stream_bet_pages(
            client,
            page_size=config.BET_PAGE_SIZE,
            before=config.BET_START_BEFORE,
            cutoff_ms=cutoff_ms,
        )

        for page in page_stream:
            totals["pages"] += 1
            batch = page["items"]
            endpoint = str(page["endpoint"])
            request_before = page.get("before")

            created_values = [
                ms
                for bet in batch
                if (ms := _extract_created_ms(bet.get("createdTime"))) is not None
            ]
            min_created = min(created_values) if created_values else None
            max_created = max(created_values) if created_values else None

            filtered = [
                bet
                for bet in batch
                if (ms := _extract_created_ms(bet.get("createdTime"))) is not None
                and ms >= cutoff_ms
            ]
            totals["fetched"] += len(batch)

            stop_triggered = min_created is not None and min_created < cutoff_ms
            if stop_triggered:
                logger.info(
                    "Cutoff reached (oldest_created_ms=%s < cutoff_ms=%s)",
                    min_created,
                    cutoff_ms,
                )

            if not filtered:
                logger.info(
                    "Page %s: fetched=%s (no bets at/after cutoff). before=%s created_ms_range=%s..%s",
                    totals["pages"],
                    len(batch),
                    request_before,
                    min_created,
                    max_created,
                )
                last_cursor = str(batch[-1].get("id")) if batch else last_cursor
                continue

            fetched_at = datetime.now(timezone.utc)
            page_raw_written = 0
            page_clean_written = 0
            for chunk in chunked(filtered, config.BET_BATCH_SIZE):
                raw_records = prepare_raw_bets(
                    chunk, fetched_at=fetched_at, endpoint=endpoint
                )
                clean_records = normalize_bets(chunk, collected_at=collected_at)

                if raw_records:
                    inserted = loader.insert_bets_raw(raw_records)
                    totals["staged_raw"] += inserted
                    page_raw_written += inserted
                if clean_records:
                    inserted = loader.insert_bets_clean(clean_records)
                    totals["staged_clean"] += inserted
                    page_clean_written += inserted

                logger.info(
                    "Processed chunk: raw=%s, clean=%s (totals raw=%s, clean=%s)",
                    len(raw_records),
                    len(clean_records),
                    totals["staged_raw"],
                    totals["staged_clean"],
                )

            logger.info(
                "Page %s: fetched=%s, staged_raw=%s, staged_clean=%s, before=%s created_ms_range=%s..%s",
                totals["pages"],
                len(batch),
                page_raw_written,
                page_clean_written,
                request_before,
                min_created,
                max_created,
            )
            last_cursor = str(batch[-1].get("id")) if batch else last_cursor

    logger.info(
        "Bets mode complete. pages=%s fetched=%s staged_raw=%s staged_clean=%s last_cursor=%s",
        totals["pages"],
        totals["fetched"],
        totals["staged_raw"],
        totals["staged_clean"],
        last_cursor,
    )


def run_contracts_mode() -> None:
    postgres_uri = config.POSTGRES_URI
    if not postgres_uri:
        raise SystemExit(
            "Postgres connection string required. Set the POSTGRES_URI environment variable."
        )

    try:
        created_since = parse_iso_datetime(config.CONTRACT_CREATED_SINCE)
    except ValueError as exc:
        raise SystemExit(f"Invalid CONTRACT_CREATED_SINCE value: {exc}") from exc

    cutoff_ms = int(created_since.timestamp() * 1000)
    loader = StageContractsLoader(postgres_uri)
    collected_at = datetime.now(timezone.utc)

    logger.info(
        "Staging contracts with createdTime >= %s (cutoff_ms=%s)",
        created_since.isoformat(),
        cutoff_ms,
    )

    totals = {
        "pages": 0,
        "fetched": 0,
        "staged_raw": 0,
        "staged_clean": 0,
    }
    last_cursor: Optional[str] = config.CONTRACT_START_BEFORE

    with ManifoldClient() as client:
        page_stream = stream_contract_pages(
            client,
            page_size=config.CONTRACT_PAGE_SIZE,
            before=config.CONTRACT_START_BEFORE,
            cutoff_ms=cutoff_ms,
        )

        for page in page_stream:
            totals["pages"] += 1
            batch = page["items"]
            endpoint = str(page["endpoint"])
            request_before = page.get("before")

            created_values = [
                ms
                for contract in batch
                if (ms := _extract_created_ms(contract.get("createdTime"))) is not None
            ]
            min_created = min(created_values) if created_values else None
            max_created = max(created_values) if created_values else None

            filtered = [
                contract
                for contract in batch
                if (ms := _extract_created_ms(contract.get("createdTime"))) is not None
                and ms >= cutoff_ms
            ]
            totals["fetched"] += len(batch)

            stop_triggered = min_created is not None and min_created < cutoff_ms
            if stop_triggered:
                logger.info(
                    "Cutoff reached (oldest_created_ms=%s < cutoff_ms=%s)",
                    min_created,
                    cutoff_ms,
                )

            if not filtered:
                logger.info(
                    "Page %s: fetched=%s (no contracts at/after cutoff). before=%s created_ms_range=%s..%s",
                    totals["pages"],
                    len(batch),
                    request_before,
                    min_created,
                    max_created,
                )
                last_cursor = str(batch[-1].get("id")) if batch else last_cursor
                continue

            fetched_at = datetime.now(timezone.utc)
            page_raw_written = 0
            page_clean_written = 0
            for chunk in chunked(filtered, config.CONTRACT_BATCH_SIZE):
                raw_records = prepare_raw_contracts(
                    chunk, fetched_at=fetched_at, endpoint=endpoint
                )
                clean_records = normalize_contracts(chunk, collected_at=collected_at)

                if raw_records:
                    inserted = loader.insert_contracts_raw(raw_records)
                    totals["staged_raw"] += inserted
                    page_raw_written += inserted
                if clean_records:
                    inserted = loader.insert_contracts_clean(clean_records)
                    totals["staged_clean"] += inserted
                    page_clean_written += inserted

                logger.info(
                    "Processed chunk: raw=%s, clean=%s (totals raw=%s, clean=%s)",
                    len(raw_records),
                    len(clean_records),
                    totals["staged_raw"],
                    totals["staged_clean"],
                )

            logger.info(
                "Page %s: fetched=%s, staged_raw=%s, staged_clean=%s, before=%s created_ms_range=%s..%s",
                totals["pages"],
                len(batch),
                page_raw_written,
                page_clean_written,
                request_before,
                min_created,
                max_created,
            )
            last_cursor = str(batch[-1].get("id")) if batch else last_cursor

    logger.info(
        "Contracts mode complete. pages=%s fetched=%s staged_raw=%s staged_clean=%s last_cursor=%s",
        totals["pages"],
        totals["fetched"],
        totals["staged_raw"],
        totals["staged_clean"],
        last_cursor,
    )


def run_comments_mode() -> None:
    postgres_uri = config.POSTGRES_URI
    if not postgres_uri:
        raise SystemExit(
            "Postgres connection string required. Set the POSTGRES_URI environment variable."
        )

    loader = StageCommentsLoader(postgres_uri)
    collected_at = datetime.now(timezone.utc)

    logger.info(
        "Staging comments for strong users (no cutoff).",
    )

    totals = {
        "pages": 0,
        "fetched": 0,
        "staged_raw": 0,
        "staged_clean": 0,
    }
    last_cursor: Optional[str] = config.COMMENT_START_BEFORE

    query = text(
        """
        SELECT user_id
        FROM stage.strong_users
        ORDER BY bet_count DESC, user_id ASC
        """
    )

    with loader.engine.begin() as conn, ManifoldClient() as client:
        result = conn.execute(query)
        user_ids = [row[0] for row in result]

        logger.info("Found %s users for comment backfill.", len(user_ids))

        for user_id in user_ids:
            logger.info("Processing comments for user %s", user_id)
            page_num = 0
            user_fetched = 0
            page_stream = stream_comment_pages(
                client,
                user_id=user_id,
                page_size=config.COMMENT_PAGE_SIZE,
                page=page_num,
            )

            for page in page_stream:
                totals["pages"] += 1
                batch = page["items"]
                user_fetched += len(batch)
                endpoint = str(page["endpoint"])
                request_page = page.get("page")

                created_values = [
                    ms
                    for comment in batch
                    if (ms := _extract_created_ms(comment.get("createdTime"))) is not None
                ]
                min_created = min(created_values) if created_values else None
                max_created = max(created_values) if created_values else None

            filtered = list(batch)
            totals["fetched"] += len(batch)

            if not filtered:
                logger.info(
                    "User %s page %s: fetched=%s (no comments). page=%s created_ms_range=%s..%s",
                    user_id,
                    totals["pages"],
                    len(batch),
                    request_page,
                    min_created,
                    max_created,
                )
                continue

            fetched_at = datetime.now(timezone.utc)
            page_raw_written = 0
            page_clean_written = 0
            for chunk in chunked(filtered, config.COMMENT_BATCH_SIZE):
                raw_records = prepare_raw_comments(
                    chunk, fetched_at=fetched_at, endpoint=endpoint
                )
                clean_records = normalize_comments(chunk, collected_at=collected_at)

                if raw_records:
                    inserted = loader.insert_comments_raw(raw_records)
                    totals["staged_raw"] += inserted
                    page_raw_written += inserted
                if clean_records:
                    inserted = loader.insert_comments_clean(clean_records)
                    totals["staged_clean"] += inserted
                    page_clean_written += inserted

                logger.info(
                    "Processed chunk: raw=%s, clean=%s (totals raw=%s, clean=%s)",
                    len(raw_records),
                    len(clean_records),
                    totals["staged_raw"],
                    totals["staged_clean"],
                )

            logger.info(
                "User %s page %s: fetched=%s, staged_raw=%s, staged_clean=%s, page=%s created_ms_range=%s..%s",
                user_id,
                totals["pages"],
                len(batch),
                page_raw_written,
                page_clean_written,
                request_page,
                min_created,
                max_created,
            )

            if user_fetched == 0:
                logger.info("No comments returned for user %s", user_id)

    logger.info(
        "Comments mode complete. pages=%s fetched=%s staged_raw=%s staged_clean=%s last_cursor=%s",
        totals["pages"],
        totals["fetched"],
        totals["staged_raw"],
        totals["staged_clean"],
        last_cursor,
    )


MODE_HANDLERS = {
    "users": run_users_mode,
    "bets": run_bets_mode,
    "contracts": run_contracts_mode,
    "comments": run_comments_mode,
}


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level, mode=args.mode)
    handler = MODE_HANDLERS[args.mode]
    handler()


if __name__ == "__main__":
    main()



WITH ranked AS (
  SELECT
    stage_row_id,
    ROW_NUMBER() OVER (
      PARTITION BY id
      ORDER BY collected_at DESC, staged_at DESC, stage_row_id DESC
    ) AS rn
  FROM stage.comments_clean
)
DELETE FROM stage.comments_clean b
USING ranked r
WHERE b.stage_row_id = r.stage_row_id
  AND r.rn > 1;
