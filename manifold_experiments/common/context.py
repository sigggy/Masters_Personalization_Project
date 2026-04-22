"""Utilities for gathering rich contract, user, and history context for experiments."""

from __future__ import annotations

from datetime import datetime
import json
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from typing import List, Sequence, Set

from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional for CLI help paths
    _np = None

if TYPE_CHECKING:  # pragma: no cover - typing import only
    import numpy as np
else:
    np = _np  # type: ignore[assignment]
from sqlalchemy import and_, lateral, literal, select, true
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy import create_engine

from manifold_common.models import (
    BetClean as BetModel,
    ContractAnswer as ContractAnswerModel,
    ContractClean as ContractModel,
    UserClean as UserModel,
)
from manifold_common.models.context_m import (
    BetRAGContext,
    CommentRAGContext,
    ContractContext,
    UserContext,
    UserGroundTruth,
)
from manifold_common.schemas.bets_s import BetClean as BetTable
from manifold_common.schemas.comments_s import CommentClean as CommentTable
from manifold_common.schemas.contracts_s import (
    ContractAnswer as ContractAnswerTable,
    ContractClean as ContractTable,
)
from manifold_common.schemas.embeddings_s import (
    BetEmbedding as BetEmbeddingTable,
    CommentEmbedding as CommentEmbeddingTable,
)
from manifold_common.schemas.users_s import UserClean as UserTable

class ContextLookupError(RuntimeError):
    """Raised when a context element cannot be retrieved."""


def _estimate_tokens(payload: Dict[str, Any]) -> int:
    """Rough token estimate using whitespace split of JSON serialization."""
    try:
        serialized = json.dumps(payload, ensure_ascii=False)
    except Exception:
        serialized = str(payload)
    approx_tokens = max(1, len(serialized) // 4)
    return approx_tokens



def _sort_by_similarity(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(items, key=lambda x: x.get("similarity") or 0.0, reverse=True)


def build_context_to_budget(
    bet_dicts: List[Dict[str, Any]],
    comment_dicts: List[Dict[str, Any]],
    total_budget_tokens: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Greedily select most similar bets/comments under a token budget split 50/50, then fill leftovers."""

    bet_budget = total_budget_tokens // 2
    comment_budget = total_budget_tokens - bet_budget

    sorted_bets = _sort_by_similarity(bet_dicts)
    sorted_comments = _sort_by_similarity(comment_dicts)

    selected_bets: List[Dict[str, Any]] = []
    used_bet_tokens = 0
    remaining_bets: List[Dict[str, Any]] = []
    for bet in sorted_bets:
        t = _estimate_tokens(bet)
        if used_bet_tokens + t <= bet_budget:
            selected_bets.append(bet)
            used_bet_tokens += t
        else:
            remaining_bets.append(bet)

    selected_comments: List[Dict[str, Any]] = []
    used_comment_tokens = 0
    remaining_comments: List[Dict[str, Any]] = []
    for comment in sorted_comments:
        t = _estimate_tokens(comment)
        if used_comment_tokens + t <= comment_budget:
            selected_comments.append(comment)
            used_comment_tokens += t
        else:
            remaining_comments.append(comment)

    leftover_budget = total_budget_tokens - (used_bet_tokens + used_comment_tokens)
    if leftover_budget > 0:
        leftovers = sorted(
            remaining_bets + remaining_comments,
            key=lambda x: x.get("similarity") or 0.0,
            reverse=True,
        )
        for item in leftovers:
            t = _estimate_tokens(item)
            if t > leftover_budget:
                continue
            leftover_budget -= t
            if item in remaining_bets:
                selected_bets.append(item)
            else:
                selected_comments.append(item)

    return selected_bets, selected_comments

def _resolve_answer_text(outcome: Optional[str], answer: Optional[str]) -> str:
    """Return the canonical answer text for a bet outcome."""

    if answer:
        text = answer.strip()
        if text:
            return text
    return (outcome or "").strip()


def build_rag_user_context(user: UserModel) -> dict:
    """Return a JSON-ready user context payload."""

    context = UserContext.from_model(user)
    return {"user_profile": context.model_dump(exclude_none=True)}


def build_rag_contract_context(contract: ContractModel) -> dict:
    """Return a JSON-ready contract context payload."""

    context = ContractContext.from_model(contract)
    return {"contract_context": context.model_dump(exclude_none=True)}


def build_engine(postgres_uri: str) -> Engine:
    """Create a SQLAlchemy engine for the given connection string."""

    if not postgres_uri:
        raise ValueError("POSTGRES_URI must be provided for experiments.")
    return create_engine(postgres_uri, future=True)


def get_contract_context(session: Session, contract_id: str) -> ContractModel:
    """Fetch the cleaned contract record as a pydantic model."""

    record = session.get(ContractTable, contract_id)
    if not record:
        raise ContextLookupError(f"Contract '{contract_id}' not found.")
    return ContractModel.model_validate(record, from_attributes=True)


def get_user_context(session: Session, user_id: str) -> UserModel:
    """Fetch the cleaned user record as a pydantic model."""

    record = session.get(UserTable, user_id)
    if not record:
        raise ContextLookupError(f"User '{user_id}' not found.")
    return UserModel.model_validate(record, from_attributes=True)


def get_bet_context(
    session: Session, bet_id: str
) -> Tuple[BetModel, Optional[ContractAnswerModel]]:
    """Fetch the cleaned bet and associated answer (if any) as pydantic models."""

    record = session.get(BetTable, bet_id)
    if not record:
        raise ContextLookupError(f"Bet '{bet_id}' not found.")
    bet = BetModel.model_validate(record, from_attributes=True)

    answer: Optional[ContractAnswerModel] = None
    if bet.answer_id:
        answer_row = session.get(ContractAnswerTable, bet.answer_id)
        if answer_row:
            answer = ContractAnswerModel.model_validate(answer_row, from_attributes=True)

    return bet, answer


def get_user_ground_truth(
    session: Session, bet_id: str
) -> Tuple[UserGroundTruth, BetModel, Optional[ContractAnswerModel]]:
    """Return the normalized ground-truth answer for a bet plus source records."""

    bet, answer = get_bet_context(session, bet_id)
    answer_text = _resolve_answer_text(bet.outcome, answer.text if answer else None)
    ground_truth = UserGroundTruth(answer_text=answer_text)
    return ground_truth, bet, answer


def _fetch_reference_bet(
    session: Session,
    contract_id: str,
) -> Optional[np.ndarray]:
    """Return the most recent embedding vector for the contract."""

    if np is None:
        raise RuntimeError("numpy is required for embedding lookups; install numpy to run experiments.")

    stmt = (
        select(BetEmbeddingTable.bet_id, BetEmbeddingTable.embedding)
        .where(BetEmbeddingTable.contract_id == contract_id)
        .order_by(BetEmbeddingTable.embedded_at.desc())
        .limit(1)
    )
    row = session.execute(stmt).first()
    if not row:
        return None
    _, embedding = row
    return np.array(embedding, dtype=np.float32)


def _vector_literal(vector: Sequence[float]) -> str:
    # pgvector text format: [1.0,2.0,3.0]
    return "[" + ",".join(f"{float(x):.10g}" for x in vector) + "]"


def gather_similar_contract_contexts(
    session: Session,
    *,
    user: UserModel,
    contract: ContractModel,
    top_k: int,
    before_time: datetime,
    allowed_outcomes: Set[str],
    reference_embedding: Optional[np.ndarray] = None,
) -> List[BetRAGContext]:
    """Return this user's historical bets (pre-``before_time``) ranked by similarity."""
    contract_embedding = reference_embedding
    if contract_embedding is None:
        contract_embedding = _fetch_reference_bet(session, contract.id)
    if contract_embedding is None:
        return []

    sql = text(
        """
        WITH hist AS MATERIALIZED (
            SELECT
                b.id AS bet_id,
                b.contract_id,
                b.answer_id,
                b.outcome,
                b.amount,
                b.created_time,
                c.question
            FROM bets_clean b
            JOIN contracts_clean c
              ON c.id = b.contract_id
            WHERE b.user_id = :user_id
              AND b.created_time < :before_time
              AND c.id <> :contract_id
              AND c.outcome_type IN :allowed_outcomes
        )
        SELECT
            h.contract_id,
            h.question,
            h.outcome,
            h.amount,
            ca.text AS answer_text,
            1.0 - (be_hist.embedding <=> CAST(:ref_vector AS vector)) AS similarity
        FROM hist h
        JOIN LATERAL (
            SELECT be.embedding
            FROM bet_embeddings be
            WHERE be.bet_id = h.bet_id
              AND be.user_id = :user_id
            LIMIT 1
        ) AS be_hist ON TRUE
        LEFT JOIN contract_answers ca
          ON ca.answer_id = h.answer_id
        ORDER BY
            (be_hist.embedding <=> CAST(:ref_vector AS vector)) ASC,
            h.created_time ASC,
            h.bet_id ASC,
            h.contract_id ASC
        LIMIT :top_k
        """
    ).bindparams(bindparam("allowed_outcomes", expanding=True))

    rows = session.execute(
        sql,
        {
            "user_id": user.id,
            "before_time": before_time,
            "contract_id": contract.id,
            "allowed_outcomes": list(allowed_outcomes),
            "ref_vector": _vector_literal(contract_embedding.tolist()),
            "top_k": top_k,
        },
    ).all()

    if not rows:
        return []

    similar_contexts: List[BetRAGContext] = []
    for row in rows:
        answer_text = _resolve_answer_text(row.outcome, row.answer_text)
        similar_contexts.append(
            BetRAGContext(
                contract_question=row.question,
                user_decision=answer_text,
                bet_amount=float(row.amount) if row.amount is not None else None,
                answer_text=answer_text,
                similarity=float(row.similarity) if row.similarity is not None else None,
            )
        )
    return similar_contexts


def gather_similar_comment_contexts(
    session: Session,
    *,
    user: UserModel,
    contract: ContractModel,
    top_k: int,
    before_time: datetime,
    max_comment_chars: int | None,
    reference_embedding: Optional[np.ndarray] = None,
) -> List[CommentRAGContext]:
    """Return this user's historical comments ranked by similarity."""
    contract_embedding = reference_embedding
    if contract_embedding is None:
        contract_embedding = _fetch_reference_bet(session, contract.id)
    if contract_embedding is None:
        return []

    sql = text(
        """
        WITH hist AS MATERIALIZED (
            SELECT
                cm.id AS comment_id,
                cm.contract_id,
                cm.created_time,
                cm.text AS comment_text,
                c.question
            FROM comments_clean cm
            JOIN contracts_clean c
              ON c.id = cm.contract_id
            WHERE cm.user_id = :user_id
              AND cm.contract_id IS NOT NULL
              AND cm.created_time < :before_time
              AND c.id <> :contract_id
        )
        SELECT
            h.contract_id,
            h.question,
            h.comment_text,
            h.created_time,
            1.0 - (ce_hist.embedding <=> CAST(:ref_vector AS vector)) AS similarity
        FROM hist h
        JOIN LATERAL (
            SELECT ce.embedding
            FROM comment_embeddings ce
            WHERE ce.comment_id = h.comment_id
            LIMIT 1
        ) AS ce_hist ON TRUE
        ORDER BY
            (ce_hist.embedding <=> CAST(:ref_vector AS vector)) ASC,
            h.created_time ASC,
            h.comment_id ASC,
            h.contract_id ASC
        LIMIT :top_k
        """
    )

    rows = session.execute(
        sql,
        {
            "user_id": user.id,
            "before_time": before_time,
            "contract_id": contract.id,
            "ref_vector": _vector_literal(contract_embedding.tolist()),
            "top_k": top_k,
        },
    ).all()

    if not rows:
        return []

    comment_contexts: List[CommentRAGContext] = []
    for row in rows:
        text_value = (row.comment_text or "").strip()
        if not text_value:
            continue
        if max_comment_chars and len(text_value) > max_comment_chars:
            text_value = text_value[:max_comment_chars]

        created_time = row.created_time.isoformat() if row.created_time else None
        comment_contexts.append(
            CommentRAGContext(
                contract_question=row.question,
                comment_text=text_value,
                comment_created_time=created_time,
                similarity=float(row.similarity) if row.similarity is not None else None,
            )
        )
    return comment_contexts




def return_raw_contexts(
    session: Session,
    *,
    user: UserModel,
    contract: ContractModel,
    top_k: int,
    before_time: datetime,
    allowed_outcomes: Set[str],
    max_comment_chars: int | None,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Return combined bet/comment contexts without applying token budget."""
    reference_embedding = _fetch_reference_bet(session, contract.id)
    if reference_embedding is None:
        return {
            "context": {
                "bets_context": [],
                "comments_context": [],
            }
        }

    bet_contexts = gather_similar_contract_contexts(
        session,
        user=user,
        contract=contract,
        top_k=top_k,
        before_time=before_time,
        allowed_outcomes=allowed_outcomes,
        reference_embedding=reference_embedding,
    )
    comment_contexts = gather_similar_comment_contexts(
        session,
        user=user,
        contract=contract,
        top_k=top_k,
        before_time=before_time,
        max_comment_chars=max_comment_chars,
        reference_embedding=reference_embedding,
    )

    bet_dicts = [context.model_dump(exclude_none=True) for context in bet_contexts]
    comment_dicts = [context.model_dump(exclude_none=True) for context in comment_contexts]

    return {
        "context": {
            "bets_context": bet_dicts,
            "comments_context": comment_dicts,
        }
    }




def return_contexts(
    session: Session,
    *,
    user: UserModel,
    contract: ContractModel,
    top_k: int,
    before_time: datetime,
    allowed_outcomes: Set[str],
    max_comment_chars: int | None,
    total_context_token_budget: int,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Return combined bet/comment contexts as a nested JSON payload."""

    raw_contexts = return_raw_contexts(
        session,
        user=user,
        contract=contract,
        top_k=top_k,
        before_time=before_time,
        allowed_outcomes=allowed_outcomes,
        max_comment_chars=max_comment_chars,
    )

    selected_bets, selected_comments = build_context_to_budget(
        bet_dicts=raw_contexts["context"]["bets_context"],
        comment_dicts=raw_contexts["context"]["comments_context"],
        total_budget_tokens=total_context_token_budget,
    )

    return {
        "context": {
            "bets_context": selected_bets,
            "comments_context": selected_comments,
        }
    }


def get_contract_answers(session: Session, contract_id: str) -> List[str]:
    """Return the list of answer texts for a contract."""

    stmt = (
        select(ContractAnswerTable)
        .where(ContractAnswerTable.contract_id == contract_id)
        .order_by(
            ContractAnswerTable.answer_index.asc(),
            ContractAnswerTable.created_time.asc(),
            ContractAnswerTable.answer_id.asc(),
        )
    )
    rows = session.execute(stmt).scalars().all()

    answer_texts: List[str] = []
    for row in rows:
        answer = ContractAnswerModel.model_validate(row, from_attributes=True)
        text = answer.text.strip()
        if text:
            answer_texts.append(text)
    return answer_texts


def create_session(postgres_uri: str) -> Session:
    """Helper that returns a session bound to a new engine."""

    engine = build_engine(postgres_uri)
    factory = sessionmaker(bind=engine, expire_on_commit=False, class_=Session)
    return factory()
