# 1. Purpose

This repository implements user-level personalization research for Manifold prediction markets:

- Ingest Manifold API data into Postgres
- Build embeddings + retrieval context
- Run personalization experiments (RAG, LoRA, Agent)
- Summarize and evaluate results

Primary components:

- `manifold_etl/` – ingest + normalize data into stage/public tables
- `manifold_api/` – internal FastAPI service over DB
- `gpu_api/` – FastAPI LoRA worker(s) for training/inference
- `manifold_experiments/` – experiment orchestration + evaluation
- `verfier_tester/` – verification parsing tests

Note: `verfier_tester` preserves a historical typo. Do not introduce new misspellings.

---

# 2. Repo Map

Core directories:

- `manifold_common/` – shared SQLAlchemy schemas + Pydantic models (foundational layer)
- `manifold_etl/` – ETL pipelines, stage→public merge scripts, DB bootstrap SQL
- `manifold_api/` – internal API, DB session setup, auth/config
- `manifold_experiments/` – experiment modes + run logging
- `manifold_experiments/agent_api/` – constrained DB/embedding tool API for agent runs
- `gpu_api/` – LoRA GPU worker service + service scripts
- `documents/` – proposal, report, and presentation assets
- `documents/project_proposal/` – LaTeX source (build artifacts are generated; DO NOT EDIT)

Ignore / DO NOT EDIT:

- `venv/`, `__pycache__/`
- Generated LaTeX artifacts
- Generated experiment plot outputs under `manifold_experiments/*/data/*_data/`

---

# 3. Safe Operating Rules

High-impact areas:

- `manifold_etl/init_db.sql` changes schemas/extensions/functions
- Stage→public merge logic in `manifold_etl/scripts/merge_stage_into_public.py`
- Strong-user refresh functions (`refresh_strong_users`, `stage.refresh_strong_users_top_1000_bets`)
- Infra service files and configs in `gpu_api/`, `manifold_api/`, and `manifold_experiments/agent_api/`

Security-sensitive files:

- Files containing connection strings or API keys
- Service files with embedded environment values
- TLS/nginx-related files and cert artifacts

Rules:

- Never commit real credentials
- Prefer environment-backed config over embedded secrets
- Do not run services, execute scripts, modify systemd/nginx configs, or run destructive DB commands — propose changes only

---

# 4. Dev Workflow

Dependencies:

- Root `requirements.txt`
- Module-level `requirements.txt` files that reference root
- GPU worker runtime requirements under `gpu_api/`

Environment templates:

- `.env.example` templates exist in ETL, experiments, and GPU components

---

# 5. Style Guide

## Data Passing
Prefer passing structured objects (dataclasses, Pydantic models, or dicts) over long parameter lists.
Functions should ideally accept and return objects, not 5+ positional arguments.
```python
# preferred
def run_experiment(config: ExperimentConfig) -> ExperimentResult: ...

# avoid
def run_experiment(user_id, mode, log_dir, top_k, before_time, split_ratio): ...
```

## Fail Loudly
Code should raise exceptions or log errors clearly rather than silently returning empty results or `None`.
Avoid bare `except` blocks that swallow errors.
```python
# preferred
result = fetch_user(user_id)
if result is None:
    raise ValueError(f"User {user_id} not found")

# avoid
try:
    result = fetch_user(user_id)
except:
    result = None
```

## Keep It Simple
Prefer flat, readable logic over speculative abstraction layers.
Introduce wrappers/interfaces only when complexity clearly requires it. This is research code, not production software.
```python
# preferred
def score_predictions(bets, contracts):
    ...

# avoid
class PredictionScoringStrategy(ABC):
    @abstractmethod
    def score(self, bets, contracts): ...
```

## Single Source of Truth for Config
All tunable values should live in one config object or settings module per component.
Do not scatter thresholds or magic numbers across call sites.
```python
# preferred
class ExperimentConfig(BaseModel):
    top_k: int = 10
    train_split_ratio: float = 0.8
    before_time: datetime

# avoid
results = retrieve_context(user_id, top_k=10)
```

## Typing (Pydantic + Pylance)
Use typed models as the default boundary contract across components.

- Config objects should be `BaseModel` subclasses
- Avoid `Any` unless explicitly justified
- Use validators for invariants
- Prefer explicit `Optional[X] = None` fields where appropriate
- Annotate all function signatures fully
- Keep code Pylance-clean
```python
# preferred
class UserContext(BaseModel):
    user_id: str
    bets: list[Bet]
    as_of_time: datetime

# avoid
def build_context(data: dict): ...
```

## Agent Clarification Policy

Agents must ask clarifying questions only when ambiguity is likely to cause wasted work or risk.

Ask before proceeding when:
- The change alters behavior and expected outputs are unclear.
- The task touches DB writes/migrations, infra (systemd/nginx), auth, or secrets.
- There are 2+ plausible designs and the repo does not already establish a pattern.

Otherwise:
- Proceed with the smallest reasonable change that matches existing patterns.
- State assumptions explicitly in the PR/summary, and leave a `[TODO]` if an assumption needs confirmation.

---

# 6. Architecture Boundaries

Layered architecture:

- `manifold_common` – foundational schema/model layer
- `manifold_etl` – ingestion and DB write layer
- `manifold_api` – DB-backed service layer
- `manifold_experiments` – orchestration/evaluation layer
- `gpu_api` – isolated LoRA runtime layer
- `agent_api` – constrained DB/embedding access layer for agent runs

Import rules (DO NOT VIOLATE):

- `manifold_common` must not import higher-level packages
- ETL/API may import `manifold_common`
- Experiments should access GPU/agent services via HTTP clients, not direct runtime imports
- `gpu_api` should remain runtime-isolated from experiment orchestration code

---

# 7. Data and Database Conventions

- PostgreSQL is the primary datastore
- `manifold_etl/init_db.sql` is the living, up-to-date reference for PostgreSQL schema definitions (tables, functions, extensions)
- `pgvector` is required (`vector(1024)` embeddings)
- SQLAlchemy sessions are used across components
- Stage tables are promoted into public tables via merge scripts
- No Alembic migration framework is currently in use

Leakage controls:

- Retrieval context is time-gated (`created_time < before_time`)
- Agent tool API enforces `as_of_time`
- Adapter sweep uses chronological split via `train_split_ratio`

---

# 8. Experiment Contract

Experiment mode registry:

- `manifold_experiments/main.py` (`EXPERIMENT_RUNNERS`)

Mode contract:

- Each mode exposes `run(*, log_dir: str)`

Standard run artifacts:

- `manifest.json`
- `scores.jsonl`
- `metrics.json`
- `error.json`
- Optional per-user details under `users/<user_id>.json`

Adapter sweep artifacts:

- `cohort.json`
- `summary.jsonl`
- Per-step runs under `steps/`

---

# 9. Deployment / Ops (Reference Only)

Infrastructure exists for:

- Nginx + TLS + systemd-backed API deployment
- GPU worker service units
- Agent tool API service unit

Agents should not interact with any of this infrastructure directly.
