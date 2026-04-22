from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING
import threading

from sqlalchemy import and_, func, lateral, literal, select, true
from sqlalchemy.orm import Session

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import SentenceTransformer as SentenceTransformerType
else:  # pragma: no cover
    SentenceTransformerType = Any  # type: ignore

from manifold_common.schemas.bets_s import BetClean as BetTable
from manifold_common.schemas.comments_s import CommentClean as CommentTable
from manifold_common.schemas.contracts_s import ContractAnswer as ContractAnswerTable
from manifold_common.schemas.contracts_s import ContractClean as ContractTable
from manifold_common.schemas.embeddings_s import BetEmbedding as BetEmbeddingTable
from manifold_common.schemas.embeddings_s import CommentEmbedding as CommentEmbeddingTable

from .config import AgentApiConfig
from .schemas import (
    BetRecord,
    BetStatsResponse,
    CommentRecord,
    ContractActivitySummary,
    GetContractBetStatsRequest,
    GetUserBetStatsRequest,
    ListUserBetsRecentRequest,
    ListUserBetsRecentResponse,
    SearchContractCommentEmbeddingsRequest,
    SearchContractCommentEmbeddingsResponse,
    SearchUserBetEmbeddingsRequest,
    SearchUserBetEmbeddingsResponse,
)


@dataclass
class ToolWarning:
    key: str


class Embedder:
    def __init__(self, config: AgentApiConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._model: Optional[SentenceTransformerType] = None

    def embed(self, text: str) -> List[float]:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is required for embedding search.")
        model = self._load_model()
        vector = model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()

    def _load_model(self) -> SentenceTransformerType:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            kwargs: Dict[str, Any] = {}
            if self._config.embedding_device:
                kwargs["device"] = self._config.embedding_device
            if SentenceTransformer is None:
                raise RuntimeError("sentence-transformers is required for embedding search.")
            model = SentenceTransformer(self._config.embedding_model_name, **kwargs)
            if self._config.embedding_max_seq_length:
                model.max_seq_length = self._config.embedding_max_seq_length
            self._model = model
            return model


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _to_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _normalize_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = value.strip()
    return text or None


def _answer_label(outcome: Optional[str], answer_text: Optional[str]) -> str:
    return (answer_text or outcome or "UNKNOWN").strip()


def _clamp(value: int, *, max_value: int, warning_key: str, warnings: List[str]) -> int:
    if value > max_value:
        warnings.append(warning_key)
        return max_value
    return value


def _window_start(as_of_time: datetime, days: int) -> datetime:
    return as_of_time - timedelta(days=days)


def _split_counts(rows: Iterable[Sequence[Any]]) -> Dict[str, int]:
    payload: Dict[str, int] = {}
    for label, count in rows:
        if label is None:
            continue
        payload[str(label)] = int(count or 0)
    return payload


def contract_activity_summary(
    session: Session,
    config: AgentApiConfig,
    request,
    *,
    warnings: List[str],
) -> ContractActivitySummary:
    as_of_time = _ensure_utc(request.as_of_time)
    window_days = _clamp(
        int(request.window_days),
        max_value=config.max_window_days,
        warning_key="window_days_clamped",
        warnings=warnings,
    )
    start_time = _window_start(as_of_time, window_days)

    exists_stmt = select(ContractTable.id).where(ContractTable.id == request.contract_id)
    if session.execute(exists_stmt).first() is None:
        raise ValueError(f"Unknown contract_id: {request.contract_id}")

    bet_conditions = and_(
        BetTable.contract_id == request.contract_id,
        BetTable.created_time < as_of_time,
        BetTable.created_time >= start_time,
    )
    comment_conditions = and_(
        CommentTable.contract_id == request.contract_id,
        CommentTable.created_time < as_of_time,
        CommentTable.created_time >= start_time,
    )

    bet_count = session.execute(select(func.count()).select_from(BetTable).where(bet_conditions)).scalar() or 0
    unique_bettors = session.execute(
        select(func.count(func.distinct(BetTable.user_id))).where(bet_conditions)
    ).scalar() or 0
    total_amount = session.execute(
        select(func.coalesce(func.sum(BetTable.amount), 0)).where(bet_conditions)
    ).scalar() or 0

    outcome_rows = session.execute(
        select(BetTable.outcome, func.count()).where(bet_conditions).group_by(BetTable.outcome)
    ).all()

    answer_rows = session.execute(
        select(
            func.coalesce(ContractAnswerTable.text, BetTable.outcome),
            func.count(),
        )
        .select_from(BetTable)
        .outerjoin(ContractAnswerTable, ContractAnswerTable.answer_id == BetTable.answer_id)
        .where(bet_conditions)
        .group_by(func.coalesce(ContractAnswerTable.text, BetTable.outcome))
    ).all()

    comment_count = session.execute(
        select(func.count()).select_from(CommentTable).where(comment_conditions)
    ).scalar() or 0
    unique_commenters = session.execute(
        select(func.count(func.distinct(CommentTable.user_id))).where(comment_conditions)
    ).scalar() or 0

    bet_sample_limit = config.sample_limit
    comment_sample_limit = config.sample_limit

    bet_rows = session.execute(
        select(
            BetTable.id,
            BetTable.contract_id,
            BetTable.created_time,
            BetTable.outcome,
            BetTable.amount,
            ContractAnswerTable.text,
            ContractTable.question,
        )
        .select_from(BetTable)
        .join(ContractTable, ContractTable.id == BetTable.contract_id)
        .outerjoin(ContractAnswerTable, ContractAnswerTable.answer_id == BetTable.answer_id)
        .where(bet_conditions)
        .order_by(BetTable.created_time.desc())
        .limit(bet_sample_limit)
    ).all()

    comment_rows = session.execute(
        select(
            CommentTable.id,
            CommentTable.contract_id,
            CommentTable.created_time,
            CommentTable.user_id,
            CommentTable.text,
        )
        .where(comment_conditions)
        .order_by(CommentTable.created_time.desc())
        .limit(comment_sample_limit)
    ).all()

    recent_bets = [
        BetRecord(
            bet_id=row.id,
            contract_id=row.contract_id,
            created_time=row.created_time,
            outcome=row.outcome,
            amount=_to_float(row.amount),
            answer_text=_normalize_text(row.text),
            contract_question=_normalize_text(row.question),
        )
        for row in bet_rows
    ]

    recent_comments = [
        CommentRecord(
            comment_id=row.id,
            contract_id=row.contract_id,
            created_time=row.created_time,
            user_id=row.user_id,
            text=(row.text or "").strip()[:400],
        )
        for row in comment_rows
    ]

    return ContractActivitySummary(
        contract_id=request.contract_id,
        as_of_time=as_of_time,
        window_days=window_days,
        bet_count=int(bet_count),
        unique_bettors=int(unique_bettors),
        total_amount=_to_float(total_amount),
        outcome_split=_split_counts(outcome_rows),
        answer_split=_split_counts(answer_rows),
        comment_count=int(comment_count),
        unique_commenters=int(unique_commenters),
        recent_bets=recent_bets,
        recent_comments=recent_comments,
    )


def list_user_bets_recent(
    session: Session,
    config: AgentApiConfig,
    request: ListUserBetsRecentRequest,
    *,
    warnings: List[str],
) -> ListUserBetsRecentResponse:
    as_of_time = _ensure_utc(request.as_of_time)
    limit = _clamp(
        int(request.limit),
        max_value=config.max_limit,
        warning_key="limit_clamped",
        warnings=warnings,
    )

    conditions = and_(
        BetTable.user_id == request.user_id,
        BetTable.created_time < as_of_time,
    )

    row_number = func.row_number().over(
        partition_by=BetTable.contract_id,
        order_by=BetTable.created_time.desc(),
    ).label("rn")

    base = (
        select(
            BetTable.id.label("bet_id"),
            BetTable.contract_id.label("contract_id"),
            BetTable.created_time.label("created_time"),
            BetTable.outcome.label("outcome"),
            BetTable.amount.label("amount"),
            ContractAnswerTable.text.label("answer_text"),
            ContractTable.question.label("contract_question"),
            row_number,
        )
        .select_from(BetTable)
        .join(ContractTable, ContractTable.id == BetTable.contract_id)
        .outerjoin(ContractAnswerTable, ContractAnswerTable.answer_id == BetTable.answer_id)
        .where(conditions)
    ).subquery()

    rows = session.execute(
        select(
            base.c.bet_id,
            base.c.contract_id,
            base.c.created_time,
            base.c.outcome,
            base.c.amount,
            base.c.answer_text,
            base.c.contract_question,
        )
        .where(base.c.rn == 1)
        .order_by(base.c.created_time.desc())
        .limit(limit)
    ).all()

    bets = [
        BetRecord(
            bet_id=row.bet_id,
            contract_id=row.contract_id,
            created_time=row.created_time,
            outcome=row.outcome,
            amount=_to_float(row.amount),
            answer_text=_normalize_text(row.answer_text),
            contract_question=_normalize_text(row.contract_question),
        )
        for row in rows
    ]

    return ListUserBetsRecentResponse(
        user_id=request.user_id,
        as_of_time=as_of_time,
        limit=limit,
        bets=bets,
    )


def get_user_bet_stats(
    session: Session,
    config: AgentApiConfig,
    request: GetUserBetStatsRequest,
    *,
    warnings: List[str],
) -> BetStatsResponse:
    as_of_time = _ensure_utc(request.as_of_time)

    conditions = and_(
        BetTable.user_id == request.user_id,
        BetTable.created_time < as_of_time,
    )

    row_number = func.row_number().over(
        partition_by=BetTable.contract_id,
        order_by=BetTable.created_time.desc(),
    ).label("rn")

    base = (
        select(
            BetTable.contract_id.label("contract_id"),
            BetTable.outcome.label("outcome"),
            BetTable.amount.label("amount"),
            ContractAnswerTable.text.label("answer_text"),
            row_number,
        )
        .select_from(BetTable)
        .outerjoin(ContractAnswerTable, ContractAnswerTable.answer_id == BetTable.answer_id)
        .where(conditions)
    ).subquery()

    bet_count = session.execute(
        select(func.count()).select_from(base).where(base.c.rn == 1)
    ).scalar() or 0
    total_amount = session.execute(
        select(func.coalesce(func.sum(base.c.amount), 0)).where(base.c.rn == 1)
    ).scalar() or 0

    outcome_rows = session.execute(
        select(base.c.outcome, func.count())
        .where(base.c.rn == 1)
        .group_by(base.c.outcome)
    ).all()

    answer_label = func.coalesce(base.c.answer_text, base.c.outcome)
    answer_rows = session.execute(
        select(answer_label, func.count()).where(base.c.rn == 1).group_by(answer_label)
    ).all()

    return BetStatsResponse(
        subject_id=request.user_id,
        as_of_time=as_of_time,
        bet_count=int(bet_count),
        total_amount=_to_float(total_amount),
        unique_contracts=int(bet_count),
        outcome_split=_split_counts(outcome_rows),
        answer_split=_split_counts(answer_rows),
    )


def get_contract_bet_stats(
    session: Session,
    config: AgentApiConfig,
    request: GetContractBetStatsRequest,
    *,
    warnings: List[str],
) -> BetStatsResponse:
    as_of_time = _ensure_utc(request.as_of_time)

    conditions = and_(
        BetTable.contract_id == request.contract_id,
        BetTable.created_time < as_of_time,
    )

    bet_count = session.execute(select(func.count()).where(conditions)).scalar() or 0
    total_amount = session.execute(
        select(func.coalesce(func.sum(BetTable.amount), 0)).where(conditions)
    ).scalar() or 0
    unique_bettors = session.execute(
        select(func.count(func.distinct(BetTable.user_id))).where(conditions)
    ).scalar() or 0

    outcome_rows = session.execute(
        select(BetTable.outcome, func.count()).where(conditions).group_by(BetTable.outcome)
    ).all()

    answer_rows = session.execute(
        select(
            func.coalesce(ContractAnswerTable.text, BetTable.outcome),
            func.count(),
        )
        .select_from(BetTable)
        .outerjoin(ContractAnswerTable, ContractAnswerTable.answer_id == BetTable.answer_id)
        .where(conditions)
        .group_by(func.coalesce(ContractAnswerTable.text, BetTable.outcome))
    ).all()

    return BetStatsResponse(
        subject_id=request.contract_id,
        as_of_time=as_of_time,
        bet_count=int(bet_count),
        total_amount=_to_float(total_amount),
        unique_bettors=int(unique_bettors),
        outcome_split=_split_counts(outcome_rows),
        answer_split=_split_counts(answer_rows),
    )


def search_user_bet_embeddings(
    session: Session,
    config: AgentApiConfig,
    embedder: Embedder,
    request: SearchUserBetEmbeddingsRequest,
    *,
    warnings: List[str],
) -> SearchUserBetEmbeddingsResponse:
    as_of_time = _ensure_utc(request.as_of_time)
    top_k = _clamp(
        int(request.top_k),
        max_value=config.max_top_k,
        warning_key="top_k_clamped",
        warnings=warnings,
    )
    query_text = (request.query_text or "").strip()
    if not query_text:
        raise ValueError("query_text must be provided")

    filters = request.filters
    contract_filter: Optional[str] = None
    if filters is not None:
        if filters.contract_id:
            contract_filter = filters.contract_id

    vector = embedder.embed(query_text)
    conditions = [
        BetTable.user_id == request.user_id,
        BetTable.created_time < as_of_time,
    ]
    if contract_filter:
        conditions.append(BetTable.contract_id == contract_filter)

    history_stmt = (
        select(
            BetTable.id.label("bet_id"),
            BetTable.contract_id.label("contract_id"),
            BetTable.created_time.label("created_time"),
            BetTable.outcome.label("outcome"),
            BetTable.amount.label("amount"),
            BetTable.answer_id.label("answer_id"),
        )
        .where(and_(*conditions))
        .cte("hist_user_bets")
    )
    embedding_lookup = lateral(
        select(BetEmbeddingTable.embedding.label("embedding"))
        .where(
            and_(
                BetEmbeddingTable.bet_id == history_stmt.c.bet_id,
                BetEmbeddingTable.user_id == request.user_id,
            )
        )
        .limit(1)
    ).alias("be_hist")
    distance_expr = embedding_lookup.c.embedding.cosine_distance(vector)
    similarity_expr = literal(1.0) - distance_expr
    row_number = func.row_number().over(
        partition_by=history_stmt.c.contract_id,
        order_by=(distance_expr.asc(), history_stmt.c.created_time.desc()),
    ).label("rn")

    base = (
        select(
            history_stmt.c.bet_id,
            history_stmt.c.contract_id,
            history_stmt.c.created_time,
            history_stmt.c.outcome,
            history_stmt.c.amount,
            history_stmt.c.answer_id,
            similarity_expr.label("similarity"),
            row_number,
        )
        .select_from(history_stmt)
        .join(embedding_lookup, true())
    ).subquery()

    rows = session.execute(
        select(
            base.c.bet_id,
            base.c.contract_id,
            base.c.created_time,
            base.c.outcome,
            base.c.amount,
            ContractAnswerTable.text.label("answer_text"),
            ContractTable.question.label("contract_question"),
            base.c.similarity,
        )
        .select_from(base)
        .join(ContractTable, ContractTable.id == base.c.contract_id)
        .outerjoin(ContractAnswerTable, ContractAnswerTable.answer_id == base.c.answer_id)
        .where(base.c.rn == 1)
        .order_by(base.c.similarity.desc())
        .limit(top_k)
    ).all()

    results = [
        BetRecord(
            bet_id=row.bet_id,
            contract_id=row.contract_id,
            created_time=row.created_time,
            outcome=row.outcome,
            amount=_to_float(row.amount),
            answer_text=_normalize_text(row.answer_text),
            contract_question=_normalize_text(row.contract_question),
            similarity=float(row.similarity) if row.similarity is not None else None,
        )
        for row in rows
    ]

    return SearchUserBetEmbeddingsResponse(
        user_id=request.user_id,
        as_of_time=as_of_time,
        top_k=top_k,
        results=results,
    )


def search_contract_comment_embeddings(
    session: Session,
    config: AgentApiConfig,
    embedder: Embedder,
    request: SearchContractCommentEmbeddingsRequest,
    *,
    warnings: List[str],
) -> SearchContractCommentEmbeddingsResponse:
    as_of_time = _ensure_utc(request.as_of_time)
    top_k = _clamp(
        int(request.top_k),
        max_value=config.max_top_k,
        warning_key="top_k_clamped",
        warnings=warnings,
    )
    query_text = (request.query_text or "").strip()
    if not query_text:
        raise ValueError("query_text must be provided")

    vector = embedder.embed(query_text)
    comment_history = (
        select(
            CommentTable.id.label("comment_id"),
            CommentTable.contract_id.label("contract_id"),
            CommentTable.created_time.label("created_time"),
            CommentTable.user_id.label("user_id"),
            CommentTable.text.label("text"),
        )
        .where(
            and_(
                CommentTable.contract_id == request.contract_id,
                CommentTable.created_time < as_of_time,
            )
        )
        .cte("hist_contract_comments")
    )
    comment_embedding_lookup = lateral(
        select(CommentEmbeddingTable.embedding.label("embedding"))
        .where(CommentEmbeddingTable.comment_id == comment_history.c.comment_id)
        .limit(1)
    ).alias("ce_hist")
    comment_distance_expr = comment_embedding_lookup.c.embedding.cosine_distance(vector)
    comment_similarity_expr = literal(1.0) - comment_distance_expr

    rows = session.execute(
        select(
            comment_history.c.comment_id,
            comment_history.c.contract_id,
            comment_history.c.created_time,
            comment_history.c.user_id,
            comment_history.c.text,
            comment_similarity_expr.label("similarity"),
        )
        .select_from(comment_history)
        .join(comment_embedding_lookup, true())
        .order_by(
            comment_distance_expr.asc(),
            comment_history.c.created_time.asc(),
            comment_history.c.comment_id.asc(),
        )
        .limit(top_k)
    ).all()

    results = [
        CommentRecord(
            comment_id=row.comment_id,
            contract_id=row.contract_id,
            created_time=row.created_time,
            user_id=row.user_id,
            text=(row.text or "").strip()[:400],
            similarity=float(row.similarity) if row.similarity is not None else None,
        )
        for row in rows
    ]

    return SearchContractCommentEmbeddingsResponse(
        contract_id=request.contract_id,
        as_of_time=as_of_time,
        top_k=top_k,
        results=results,
    )
