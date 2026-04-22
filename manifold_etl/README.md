# Manifold ETL (Minimal)

## Setup

- Install dependencies: `pip install -r ../requirements.txt`
- Export the Postgres URI: `export POSTGRES_URI=postgresql://user:pass@host:port/dbname`
- (Optional) choose a log directory: `export LOG_DIR=logs`
- Create/upgrade schema objects: `psql "$POSTGRES_URI" -f init_db.sql`

## Run Pipelines

- Users staging ingestion (writes only to `stage.users_raw` + `stage.users_clean`):
  - `python -m manifold_etl.main -m users`
  - Tune `USER_CREATED_SINCE`, `USER_PAGE_SIZE`, and `USER_BATCH_SIZE` in `config.py`
- Bets staging ingestion (writes only to `stage.bets_raw` + `stage.bets_clean`):
  - `python -m manifold_etl.main -m bets`
  - Tune `BET_CREATED_SINCE`, `BET_PAGE_SIZE`, and `BET_BATCH_SIZE` in `config.py`
- Contracts staging ingestion (writes only to `stage.contracts_raw` + `stage.contracts_clean`):
  - `python -m manifold_etl.main -m contracts`
  - Tune `CONTRACT_CREATED_SINCE`, `CONTRACT_PAGE_SIZE`, and `CONTRACT_BATCH_SIZE` in `config.py`
- Comments staging ingestion (writes only to `stage.comments_raw` + `stage.comments_clean`):
  - `python -m manifold_etl.main -m comments`
  - Tune `COMMENT_CREATED_SINCE`, `COMMENT_PAGE_SIZE`, and `COMMENT_BATCH_SIZE` in `config.py`

## Staging Utilities

- Create a snapshot of `public` tables (for rollback safety):
  - `python -m manifold_etl.scripts.create_snapshot`
  - Optional custom name: `python -m manifold_etl.scripts.create_snapshot --schema-name public_snapshot_manual`
- Populate staged contract answers from `stage.contracts_raw`:
  - `python -m manifold_etl.scripts.backfill_contract_answers`
- Refresh staged strong users (top 1000 by bet count):
  - `SELECT stage.refresh_strong_users_top_1000_bets();`

## Embeddings (Staged)

- Embed staged strong-user bets (writes to `stage.bet_embeddings` via internal API):
  - `python -m manifold_etl.scripts.embed_strong_user_bets`
- Embed staged strong-user comments (writes to `stage.comment_embeddings` via internal API):
  - `python -m manifold_etl.scripts.embed_user_comments`

## Merge (Staged -> Public)

- Merge staged data into public tables (insert-only):
  - `python -m manifold_etl.scripts.merge_stage_into_public`
  - Logs stream to stdout and rotate under `LOG_DIR`
  - Adjust `USER_BATCH_SIZE` / `USER_PAGE_SIZE` in `config.py` as needed
- Add new ETL modes by extending `MODE_HANDLERS` in `main.py`

## Database Commands

- Connect: `psql -h localhost -U admin -d manifold_personalization_research`
- Refresh high-activity users:
  - `SELECT refresh_strong_users();`
  - Verify results: `SELECT * FROM strong_users ORDER BY bet_count DESC LIMIT 5;`

## Embedding Backfill

- Ensure `strong_users` is refreshed
- Run embeddings: `python -m manifold_etl.scripts.embed_strong_user_bets`
  - Streams pending bets, generates BAAI/bge-m3 embeddings, and upserts into `bet_embeddings`
