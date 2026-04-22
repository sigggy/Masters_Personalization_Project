BEGIN;

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Cleaned user table
CREATE TABLE IF NOT EXISTS users_clean (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    name TEXT NOT NULL,
    avatar_url TEXT,
    bio TEXT,
    website TEXT,
    banner_url TEXT,
    discord_handle TEXT,
    twitter_handle TEXT,
    created_time TIMESTAMPTZ NOT NULL,
    last_updated_time TIMESTAMPTZ,
    last_login TIMESTAMPTZ,
    sweepstakes_verified_time TIMESTAMPTZ,
    is_bot BOOLEAN NOT NULL DEFAULT FALSE,
    is_admin BOOLEAN NOT NULL DEFAULT FALSE,
    is_trustworthy BOOLEAN NOT NULL DEFAULT FALSE,
    is_banned BOOLEAN,
    is_banned_from_mana BOOLEAN,
    is_banned_from_sweepcash BOOLEAN,
    is_advanced_trader BOOLEAN,
    id_verified BOOLEAN,
    verified_phone BOOLEAN,
    sweepstakes_verified BOOLEAN,
    kyc_status TEXT,
    referred_by_user_id TEXT,
    total_profit NUMERIC,
    total_volume NUMERIC,
    current_betting_streak INTEGER,
    follower_count INTEGER,
    creator_traders JSONB NOT NULL,
    next_loan_cached NUMERIC,
    resolved_profit_adjustment NUMERIC,
    balance NUMERIC NOT NULL,
    cash_balance NUMERIC,
    spice_balance NUMERIC,
    total_deposits NUMERIC NOT NULL,
    total_cash_deposits NUMERIC,
    url TEXT,
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_users_clean_username ON users_clean (username);
CREATE INDEX IF NOT EXISTS idx_users_clean_referred_by ON users_clean (referred_by_user_id);

-- Raw user table
CREATE TABLE IF NOT EXISTS users_raw (
    id TEXT PRIMARY KEY,
    payload JSONB NOT NULL,
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- Cleaned bet table
CREATE TABLE IF NOT EXISTS bets_clean (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    contract_id TEXT NOT NULL,
    answer_id TEXT,
    created_time TIMESTAMPTZ NOT NULL,
    updated_time TIMESTAMPTZ,
    amount NUMERIC NOT NULL,
    loan_amount NUMERIC,
    outcome TEXT NOT NULL,
    shares NUMERIC NOT NULL,
    prob_before NUMERIC NOT NULL,
    prob_after NUMERIC NOT NULL,
    liquidity_fee NUMERIC,
    creator_fee NUMERIC,
    platform_fee NUMERIC,
    is_api BOOLEAN,
    is_redemption BOOLEAN NOT NULL,
    challenge_slug TEXT,
    reply_to_comment_id TEXT,
    bet_group_id TEXT,
    limit_prob NUMERIC,
    is_cancelled BOOLEAN,
    order_amount NUMERIC,
    is_filled BOOLEAN,
    expires_at TIMESTAMPTZ,
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- Raw bet table
CREATE TABLE IF NOT EXISTS bets_raw (
    id TEXT PRIMARY KEY,
    payload JSONB NOT NULL,
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- Cleaned comment table
CREATE TABLE IF NOT EXISTS comments_clean (
    id TEXT PRIMARY KEY,
    comment_type TEXT NOT NULL,
    user_id TEXT NOT NULL,
    contract_id TEXT,
    reply_to_comment_id TEXT,
    created_time TIMESTAMPTZ NOT NULL,
    content JSONB NOT NULL,
    text TEXT NOT NULL,
    likes INTEGER,
    dislikes INTEGER,
    hidden BOOLEAN,
    pinned BOOLEAN,
    deleted BOOLEAN,
    edited_time TIMESTAMPTZ,
    is_api BOOLEAN,
    user_username TEXT NOT NULL,
    user_name TEXT NOT NULL,
    user_avatar_url TEXT,
    bet_id TEXT,
    bettor_id TEXT,
    bettor_username TEXT,
    bet_amount NUMERIC,
    bet_outcome TEXT,
    visibility TEXT,
    bounty_awarded NUMERIC,
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    claimed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_comments_clean_user ON comments_clean (user_id);
CREATE INDEX IF NOT EXISTS idx_comments_clean_contract ON comments_clean (contract_id);
CREATE INDEX IF NOT EXISTS idx_comments_clean_created_time ON comments_clean (created_time DESC);


-- Raw comment table
CREATE TABLE IF NOT EXISTS comments_raw (
    id TEXT PRIMARY KEY,
    payload JSONB NOT NULL,
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- Cleaned contract table
CREATE TABLE IF NOT EXISTS contracts_clean (
    id TEXT PRIMARY KEY,
    slug TEXT NOT NULL,
    creator_id TEXT NOT NULL,
    creator_name TEXT NOT NULL,
    creator_username TEXT NOT NULL,
    question TEXT NOT NULL,
    description_raw TEXT,
    visibility TEXT NOT NULL,
    token TEXT NOT NULL,
    outcome_type TEXT,
    mechanism TEXT,
    created_time TIMESTAMPTZ NOT NULL,
    last_updated_time TIMESTAMPTZ NOT NULL,
    close_time TIMESTAMPTZ,
    last_bet_time TIMESTAMPTZ,
    last_comment_time TIMESTAMPTZ,
    is_resolved BOOLEAN NOT NULL,
    resolution TEXT,
    resolution_probability NUMERIC,
    resolution_time TIMESTAMPTZ,
    volume NUMERIC NOT NULL,
    volume_24h NUMERIC,
    popularity_score NUMERIC,
    view_count NUMERIC,
    unique_bettor_count INTEGER NOT NULL,
    deleted BOOLEAN,
    group_slugs TEXT[],
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_contracts_clean_creator ON contracts_clean (creator_id);
CREATE INDEX IF NOT EXISTS idx_contracts_clean_created_time
    ON contracts_clean (created_time DESC);
CREATE INDEX IF NOT EXISTS idx_contracts_clean_updated_time
    ON contracts_clean (last_updated_time DESC);
CREATE INDEX IF NOT EXISTS idx_contracts_clean_group_slugs
    ON contracts_clean USING GIN (group_slugs);

-- Contract answers derived from raw payloads
CREATE TABLE IF NOT EXISTS contract_answers (
    answer_id TEXT PRIMARY KEY,
    contract_id TEXT NOT NULL REFERENCES contracts_clean(id) ON DELETE CASCADE,
    answer_index INTEGER,
    text TEXT NOT NULL,
    prob NUMERIC,
    pool_yes NUMERIC,
    pool_no NUMERIC,
    is_other BOOLEAN,
    created_time TIMESTAMPTZ,
    total_liquidity NUMERIC,
    source TEXT NOT NULL DEFAULT 'from_payload'
);

CREATE INDEX IF NOT EXISTS idx_contract_answers_contract
    ON contract_answers (contract_id);

-- Raw contract table
CREATE TABLE IF NOT EXISTS contracts_raw (
    id TEXT PRIMARY KEY,
    payload JSONB NOT NULL,
    collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- Strong Users table 
CREATE TABLE IF NOT EXISTS strong_users (
    user_id TEXT PRIMARY KEY REFERENCES users_clean(id),
    bet_count INTEGER NOT NULL,
    comment_count INTEGER NOT NULL,
    refreshed_at TIMESTAMPTZ NOT NULL
);

-- Commands for updating/filling the table with info 
CREATE OR REPLACE FUNCTION refresh_strong_users() RETURNS void AS $$
BEGIN
    -- 1. Clear existing data
    TRUNCATE TABLE strong_users;

    -- 2. Insert pre-aggregated counts from bets and comments
    INSERT INTO strong_users (user_id, bet_count, comment_count, refreshed_at)
    SELECT
        u.id AS user_id,
        b.bet_count,
        c.comment_count,
        NOW() AS refreshed_at
    FROM users_clean AS u
    JOIN (
        SELECT user_id, COUNT(*) AS bet_count
        FROM bets_clean
        GROUP BY user_id
    ) AS b ON b.user_id = u.id
    JOIN (
        SELECT user_id, COUNT(*) AS comment_count
        FROM comments_clean
        GROUP BY user_id
    ) AS c ON c.user_id = u.id
    WHERE b.bet_count >= 100
      AND c.comment_count >= 100;
END;
$$ LANGUAGE plpgsql;


CREATE EXTENSION IF NOT EXISTS vector;

-- Bet Embeddings Table
CREATE TABLE IF NOT EXISTS bet_embeddings (
    bet_id TEXT PRIMARY KEY REFERENCES bets_clean(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users_clean(id) ON DELETE CASCADE,
    contract_id TEXT NOT NULL REFERENCES contracts_clean(id) ON DELETE CASCADE,
    embedding vector(1024),
    model_name TEXT,
    model_version TEXT,
    embedded_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Index for quick lookups by user
CREATE INDEX IF NOT EXISTS idx_bet_embeddings_user
    ON bet_embeddings (user_id);

-- Index for quick lookups by contract 
CREATE INDEX IF NOT EXISTS idx_bet_embeddings_contract_user
    ON bet_embeddings (contract_id, user_id);

-- Vector similarity index
CREATE INDEX IF NOT EXISTS idx_bet_embeddings_vector
    ON bet_embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE TABLE IF NOT EXISTS comment_embeddings (
    comment_id TEXT PRIMARY KEY REFERENCES comments_clean(id) ON DELETE CASCADE,
    embedding vector(1024) NOT NULL,
    embedded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Vector similarity index
CREATE INDEX IF NOT EXISTS idx_comment_embeddings_vector
    ON comment_embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Stage Embeddings
CREATE TABLE IF NOT EXISTS stage.bet_embeddings (
    bet_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    contract_id TEXT NOT NULL,
    embedding vector(1024),
    model_name TEXT,
    model_version TEXT,
    embedded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_stage_bet_embeddings_user
    ON stage.bet_embeddings (user_id);

CREATE INDEX IF NOT EXISTS idx_stage_bet_embeddings_contract_user
    ON stage.bet_embeddings (contract_id, user_id);

CREATE INDEX IF NOT EXISTS idx_stage_bet_embeddings_vector
    ON stage.bet_embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE TABLE IF NOT EXISTS stage.comment_embeddings (
    comment_id TEXT PRIMARY KEY,
    embedding vector(1024) NOT NULL,
    embedded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_stage_comment_embeddings_vector
    ON stage.comment_embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);


--Staging Tables 
CREATE SCHEMA IF NOT EXISTS stage;

CREATE TABLE IF NOT EXISTS stage.users_raw (
  stage_row_id bigserial PRIMARY KEY,
  fetched_at timestamptz NOT NULL DEFAULT now(),
  endpoint text NOT NULL,          -- e.g. 'GET /v0/user/{id}' or 'GET /v0/users'
  id text NOT NULL,
  payload jsonb NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stage_users_raw_id
  ON stage.users_raw(id);

CREATE INDEX IF NOT EXISTS idx_stage_users_raw_fetched_at
  ON stage.users_raw(fetched_at);


CREATE TABLE IF NOT EXISTS stage.users_clean (
  stage_row_id bigserial PRIMARY KEY,
  staged_at timestamptz NOT NULL DEFAULT now(),

  -- the same columns as users_clean
  id TEXT NOT NULL,
  username TEXT NOT NULL,
  name TEXT NOT NULL,
  avatar_url TEXT,
  bio TEXT,
  website TEXT,
  banner_url TEXT,
  discord_handle TEXT,
  twitter_handle TEXT,
  created_time TIMESTAMPTZ NOT NULL,
  last_updated_time TIMESTAMPTZ,
  last_login TIMESTAMPTZ,
  sweepstakes_verified_time TIMESTAMPTZ,
  is_bot BOOLEAN NOT NULL DEFAULT FALSE,
  is_admin BOOLEAN NOT NULL DEFAULT FALSE,
  is_trustworthy BOOLEAN NOT NULL DEFAULT FALSE,
  is_banned BOOLEAN,
  is_banned_from_mana BOOLEAN,
  is_banned_from_sweepcash BOOLEAN,
  is_advanced_trader BOOLEAN,
  id_verified BOOLEAN,
  verified_phone BOOLEAN,
  sweepstakes_verified BOOLEAN,
  kyc_status TEXT,
  referred_by_user_id TEXT,
  total_profit NUMERIC,
  total_volume NUMERIC,
  current_betting_streak INTEGER,
  follower_count INTEGER,
  creator_traders JSONB NOT NULL,
  next_loan_cached NUMERIC,
  resolved_profit_adjustment NUMERIC,
  balance NUMERIC NOT NULL,
  cash_balance NUMERIC,
  spice_balance NUMERIC,
  total_deposits NUMERIC NOT NULL,
  total_cash_deposits NUMERIC,
  url TEXT,
  collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_stage_users_clean_id
  ON stage.users_clean(id);

CREATE INDEX IF NOT EXISTS idx_stage_users_clean_username
  ON stage.users_clean(username);

CREATE INDEX IF NOT EXISTS idx_stage_users_clean_staged_at
  ON stage.users_clean(staged_at);

--Stage Bets 

CREATE SCHEMA IF NOT EXISTS stage;

CREATE TABLE IF NOT EXISTS stage.bets_raw (
  stage_row_id bigserial PRIMARY KEY,
  fetched_at timestamptz NOT NULL DEFAULT now(),
  endpoint text NOT NULL,     -- e.g. 'GET /v0/bets', 'GET /v0/bets?userId=...'
  id text NOT NULL,
  payload jsonb NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stage_bets_raw_id
  ON stage.bets_raw(id);

CREATE INDEX IF NOT EXISTS idx_stage_bets_raw_fetched_at
  ON stage.bets_raw(fetched_at);


CREATE TABLE IF NOT EXISTS stage.bets_clean (
  stage_row_id bigserial PRIMARY KEY,
  staged_at timestamptz NOT NULL DEFAULT now(),

  -- same columns as bets_clean
  id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  contract_id TEXT NOT NULL,
  answer_id TEXT,
  created_time TIMESTAMPTZ NOT NULL,
  updated_time TIMESTAMPTZ,
  amount NUMERIC NOT NULL,
  loan_amount NUMERIC,
  outcome TEXT NOT NULL,
  shares NUMERIC NOT NULL,
  prob_before NUMERIC NOT NULL,
  prob_after NUMERIC NOT NULL,
  liquidity_fee NUMERIC,
  creator_fee NUMERIC,
  platform_fee NUMERIC,
  is_api BOOLEAN,
  is_redemption BOOLEAN NOT NULL,
  challenge_slug TEXT,
  reply_to_comment_id TEXT,
  bet_group_id TEXT,
  limit_prob NUMERIC,
  is_cancelled BOOLEAN,
  order_amount NUMERIC,
  is_filled BOOLEAN,
  expires_at TIMESTAMPTZ,
  collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_stage_bets_clean_id
  ON stage.bets_clean(id);

CREATE INDEX IF NOT EXISTS idx_stage_bets_clean_user_created
  ON stage.bets_clean(user_id, created_time DESC);

CREATE INDEX IF NOT EXISTS idx_stage_bets_clean_contract_created
  ON stage.bets_clean(contract_id, created_time DESC);

CREATE INDEX IF NOT EXISTS idx_stage_bets_clean_created_time
  ON stage.bets_clean(created_time DESC);


-- Contract Staging  
-- 1) Raw contracts staging
CREATE TABLE IF NOT EXISTS stage.contracts_raw (
  stage_row_id bigserial PRIMARY KEY,
  fetched_at timestamptz NOT NULL DEFAULT now(),
  endpoint text NOT NULL,          -- e.g. 'GET /v0/markets', 'GET /v0/market/{id}'
  id text NOT NULL,
  payload jsonb NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stage_contracts_raw_id
  ON stage.contracts_raw(id);

CREATE INDEX IF NOT EXISTS idx_stage_contracts_raw_fetched_at
  ON stage.contracts_raw(fetched_at);


-- 2) Clean contracts staging (same shape as public.contracts_clean)
CREATE TABLE IF NOT EXISTS stage.contracts_clean (
  stage_row_id bigserial PRIMARY KEY,
  staged_at timestamptz NOT NULL DEFAULT now(),

  id TEXT NOT NULL,
  slug TEXT NOT NULL,
  creator_id TEXT NOT NULL,
  creator_name TEXT NOT NULL,
  creator_username TEXT NOT NULL,
  question TEXT NOT NULL,
  description_raw TEXT,
  visibility TEXT NOT NULL,
  token TEXT NOT NULL,
  outcome_type TEXT,
  mechanism TEXT,
  created_time TIMESTAMPTZ NOT NULL,
  last_updated_time TIMESTAMPTZ NOT NULL,
  close_time TIMESTAMPTZ,
  last_bet_time TIMESTAMPTZ,
  last_comment_time TIMESTAMPTZ,
  is_resolved BOOLEAN NOT NULL,
  resolution TEXT,
  resolution_probability NUMERIC,
  resolution_time TIMESTAMPTZ,
  volume NUMERIC NOT NULL,
  volume_24h NUMERIC,
  popularity_score NUMERIC,
  view_count NUMERIC,
  unique_bettor_count INTEGER NOT NULL,
  deleted BOOLEAN,
  group_slugs TEXT[],
  collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Critical indexes for embedding join + time filtering
CREATE INDEX IF NOT EXISTS idx_stage_contracts_clean_id
  ON stage.contracts_clean(id);

CREATE INDEX IF NOT EXISTS idx_stage_contracts_clean_created_time
  ON stage.contracts_clean(created_time DESC);

CREATE INDEX IF NOT EXISTS idx_stage_contracts_clean_updated_time
  ON stage.contracts_clean(last_updated_time DESC);

-- Only needed if you will filter on group_slugs during staging
CREATE INDEX IF NOT EXISTS idx_stage_contracts_clean_group_slugs
  ON stage.contracts_clean USING GIN (group_slugs);

-- 3) Contract answers staging (derived from stage.contracts_raw payloads)
CREATE TABLE IF NOT EXISTS stage.contract_answers (
  answer_id TEXT PRIMARY KEY,
  contract_id TEXT NOT NULL,
  answer_index INTEGER,
  text TEXT NOT NULL,
  prob NUMERIC,
  pool_yes NUMERIC,
  pool_no NUMERIC,
  is_other BOOLEAN,
  created_time TIMESTAMPTZ,
  total_liquidity NUMERIC,
  source TEXT NOT NULL DEFAULT 'from_payload'
);

CREATE INDEX IF NOT EXISTS idx_stage_contract_answers_contract
  ON stage.contract_answers (contract_id);


--Comments Staging 

CREATE TABLE IF NOT EXISTS stage.comments_raw (
  stage_row_id bigserial PRIMARY KEY,
  fetched_at timestamptz NOT NULL DEFAULT now(),
  endpoint text NOT NULL,        -- e.g. 'GET /v0/comments?contractId=...'
  id text NOT NULL,
  payload jsonb NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stage_comments_raw_id
  ON stage.comments_raw(id);

CREATE INDEX IF NOT EXISTS idx_stage_comments_raw_fetched_at
  ON stage.comments_raw(fetched_at);


CREATE TABLE IF NOT EXISTS stage.comments_clean (
  stage_row_id bigserial PRIMARY KEY,
  staged_at timestamptz NOT NULL DEFAULT now(),

  id TEXT NOT NULL,
  comment_type TEXT NOT NULL,
  user_id TEXT NOT NULL,
  contract_id TEXT,
  reply_to_comment_id TEXT,
  created_time TIMESTAMPTZ NOT NULL,
  content JSONB NOT NULL,
  text TEXT NOT NULL,
  likes INTEGER,
  dislikes INTEGER,
  hidden BOOLEAN,
  pinned BOOLEAN,
  deleted BOOLEAN,
  edited_time TIMESTAMPTZ,
  is_api BOOLEAN,
  user_username TEXT NOT NULL,
  user_name TEXT NOT NULL,
  user_avatar_url TEXT,
  bet_id TEXT,
  bettor_id TEXT,
  bettor_username TEXT,
  bet_amount NUMERIC,
  bet_outcome TEXT,
  visibility TEXT,
  bounty_awarded NUMERIC,
  collected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
  claimed_at TIMESTAMPTZ
);

-- Core lookup + filtering indexes
CREATE INDEX IF NOT EXISTS idx_stage_comments_clean_id
  ON stage.comments_clean(id);

CREATE INDEX IF NOT EXISTS idx_stage_comments_clean_user
  ON stage.comments_clean(user_id);

CREATE INDEX IF NOT EXISTS idx_stage_comments_clean_contract
  ON stage.comments_clean(contract_id);

CREATE INDEX IF NOT EXISTS idx_stage_comments_clean_created_time
  ON stage.comments_clean(created_time DESC);


--Stage Strong users (ordered only by bets)
CREATE TABLE IF NOT EXISTS stage.strong_users (
    user_id TEXT PRIMARY KEY,
    bet_count INTEGER NOT NULL,
    comment_count INTEGER NOT NULL,
    refreshed_at TIMESTAMPTZ NOT NULL
);

CREATE OR REPLACE FUNCTION stage.refresh_strong_users_top_1000_bets()
RETURNS void AS $$
BEGIN
  TRUNCATE TABLE stage.strong_users;

  INSERT INTO stage.strong_users (user_id, bet_count, comment_count, refreshed_at)
  SELECT
    ranked.user_id,
    ranked.bet_count,
    0 AS comment_count,
    NOW() AS refreshed_at
  FROM (
    SELECT
      b.user_id,
      COUNT(*)::int AS bet_count,
      MAX(b.created_time) AS last_bet_time
    FROM stage.bets_clean b
    WHERE b.user_id IS NOT NULL
    GROUP BY b.user_id
    ORDER BY COUNT(*) DESC, MAX(b.created_time) DESC, b.user_id ASC
    LIMIT 1000
  ) AS ranked;
END;
$$ LANGUAGE plpgsql;


-- Strongest Users Section 
CREATE TABLE IF NOT EXISTS strongest_users (
    user_id TEXT PRIMARY KEY REFERENCES strong_users(user_id) ON DELETE CASCADE,

    -- Snapshot stats from strong_users (copied on refresh)
    bet_count INTEGER NOT NULL,
    comment_count INTEGER NOT NULL,
    refreshed_at TIMESTAMPTZ NOT NULL,

    -- Scheduling controls
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    epoch_target INTEGER NOT NULL DEFAULT 0,
    epochs_completed INTEGER NOT NULL DEFAULT 0,

    -- Lock + status
    status TEXT NOT NULL DEFAULT 'idle',   -- idle | training
    locked_by TEXT,

    -- Best summary only (not per-epoch history)
    best_val_metric DOUBLE PRECISION,
    best_epoch INTEGER,
    best_lambda DOUBLE PRECISION,

    -- Error + bookkeeping
    last_error TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS strongest_users_sched_idx
ON strongest_users (is_active, status, epochs_completed, updated_at, user_id);

CREATE OR REPLACE FUNCTION refresh_strongest_users(
    p_limit INTEGER DEFAULT 16,
    p_epoch_target INTEGER DEFAULT 0
) RETURNS void AS $$
BEGIN
    TRUNCATE TABLE strongest_users;

    INSERT INTO strongest_users (
        user_id,
        bet_count,
        comment_count,
        refreshed_at,
        epoch_target
    )
    SELECT
        su.user_id,
        su.bet_count,
        su.comment_count,
        su.refreshed_at,
        p_epoch_target
    FROM strong_users su
    ORDER BY su.bet_count DESC, su.comment_count DESC, su.user_id ASC
    LIMIT p_limit;
END;
$$ LANGUAGE plpgsql;