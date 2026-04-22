from __future__ import annotations

from datetime import datetime
import json
import logging
from typing import Any, Mapping, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from manifold_common.schemas.bets_s import BetClean as BetTable
from manifold_common.schemas.comments_s import CommentClean as CommentTable

_BETS_COMPACTION_PROMPT_TEMPLATE = """\
You are maintaining a compact behavioral memory of a user's betting history on a prediction market platform.
This memory will be injected into future prompts to help predict how the user will bet on new contracts.

Your task: merge the existing memory with new bet events into a single updated memory block.

Focus on preserving:
- Recurring topics, markets, or contract types the user bets on
- Directional tendencies (does the user tend to bet YES/NO, favor underdogs, follow consensus?)
- Bet sizing patterns if meaningful (large vs small amounts)
- Any notable individual bets worth remembering (unusual size, strong conviction)

Rules:
1. Use only facts from the input — never invent details.
2. Be concise. Prefer patterns over exhaustive lists.
3. Output must not exceed {max_chars} characters.
4. Return plain text only — no JSON, no markdown, no headers.
5. If current_memory is empty, summarize only the new events.

Current memory:
{current_memory}

New bet events:
{events}
"""

_COMMENTS_COMPACTION_PROMPT_TEMPLATE = """\
You are maintaining a compact behavioral memory of a user's comment history on a prediction market platform.
This memory will be injected into future prompts to help predict how the user will bet on new contracts.

Your task: merge the existing memory with new comment events into a single updated memory block.

Focus on preserving:
- Topics and domains the user engages with most
- The user's reasoning style (data-driven, intuitive, contrarian, deferential to experts?)
- Confidence and tone patterns (hedged vs assertive, how often they update views)
- Any specific strong opinions or domain expertise that appears repeatedly

Rules:
1. Use only facts from the input — never invent details.
2. Be concise. Prefer patterns and characterizations over quoting comments verbatim.
3. Output must not exceed {max_chars} characters.
4. Return plain text only — no JSON, no markdown, no headers.
5. If current_memory is empty, summarize only the new events.

Current memory:
{current_memory}

New comment events:
{events}
"""

_TOKEN_EST_CHARS_PER_TOKEN = 4


class CompactorConfig(BaseModel):
    """Tunable parameters for the user context compactor."""

    model_config = ConfigDict(frozen=True)

    checkout_every_k_steps: int = Field(default=5, ge=1)
    checkout_contract_batch_size: int = Field(default=256, ge=1)
    comment_fetch_limit: int = Field(default=500, ge=1)

    bets_compact_count_threshold: int = Field(default=7, ge=1)
    comments_compact_count_threshold: int = Field(default=5, ge=1)
    comments_compact_chars_threshold: int = Field(default=1500, ge=1)

    max_bet_chars_per_event: int = Field(default=400, ge=1)
    max_comment_chars_per_event: int = Field(default=600, ge=1)
    max_memory_chars_bets: int = Field(default=4000, ge=1)
    max_memory_chars_comments: int = Field(default=6000, ge=1)

    llm_max_tokens_bets: int | None = None
    llm_max_tokens_comments: int | None = None


class BetEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    bet_id: str
    user_id: str
    contract_id: str
    created_time: datetime
    answer_text: str
    amount: float | None = None
    outcome: str | None = None
    contract_question: str | None = None


class CommentEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    comment_id: str
    user_id: str
    contract_id: str
    created_time: datetime
    text: str


class CommentCursor(BaseModel):
    last_seen_time: datetime | None = None
    last_seen_id: str | None = None


class CompactorSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    step_index: int
    current_as_of_time: datetime | None
    last_cycle_step: int | None
    ledger_bets_count: int
    ledger_comments_count: int
    safe_bets_buffer_count: int
    safe_comments_buffer_count: int
    bets_memory_chars: int
    comments_memory_chars: int
    pending_contract_count: int
    released_contract_count: int
    round_compactor_total_tokens: int
    lifetime_compactor_total_tokens: int
    round_compactor_calls: int
    lifetime_compactor_calls: int
    comments_cursor: CommentCursor


class CompactorLLMClient(Protocol):
    def generate(self, prompt: str, *, max_tokens: int | None = None) -> str:
        ...


class NextBetLookupFn(Protocol):
    def __call__(
        self, *, user_id: str, contract_ids: list[str], after_time: datetime
    ) -> dict[str, datetime | None]:
        ...


class FetchCommentsFn(Protocol):
    def __call__(
        self, *, user_id: str, cursor: CommentCursor, as_of_time: datetime, limit: int
    ) -> list[CommentEvent]:
        ...


class UserContextCompactor:
    """Passive three-layer user memory compactor."""

    def __init__(
        self,
        config: CompactorConfig | None = None,
        *,
        llm_client: CompactorLLMClient,
        logger: logging.Logger | None = None,
    ) -> None:
        if llm_client is None:
            raise ValueError("UserContextCompactor requires an llm_client for compaction.")
        self.config = config or CompactorConfig()
        self._llm = llm_client
        self._logger = logger or logging.getLogger(__name__)

        self._step_index = 0
        self._current_as_of_time: datetime | None = None
        self._last_cycle_step: int | None = None

        self._bets_memory = ""
        self._comments_memory = ""

        self._bets_ledger_by_contract: dict[str, list[BetEvent]] = {}
        self._comments_ledger_by_contract: dict[str, list[CommentEvent]] = {}
        self._safe_bets_buffer: list[BetEvent] = []
        self._safe_comments_buffer: list[CommentEvent] = []

        self._pending_contract_ids: set[str] = set()
        self._released_contract_ids: set[str] = set()
        self._seen_bet_ids: set[str] = set()
        self._seen_comment_ids: set[str] = set()
        self._comments_cursor = CommentCursor()
        self._round_compactor_total_tokens = 0
        self._round_compactor_calls = 0
        self._lifetime_compactor_total_tokens = 0
        self._lifetime_compactor_calls = 0

    def begin_round(self, *, as_of_time: datetime) -> None:
        self._step_index += 1
        self._current_as_of_time = as_of_time
        self._round_compactor_total_tokens = 0
        self._round_compactor_calls = 0

    def get_compacted_context(self) -> tuple[str, str]:
        return self._bets_memory, self._comments_memory

    def round_token_usage(self) -> dict[str, int]:
        return {
            "total_tokens": int(self._round_compactor_total_tokens),
            "calls": int(self._round_compactor_calls),
        }

    def observe_bet(self, *, event: BetEvent, as_of_time: datetime) -> None:
        self._validate_as_of_time(as_of_time)
        self._validate_event_time(event.created_time, as_of_time=as_of_time, event_name="bet")

        if event.bet_id in self._seen_bet_ids:
            return
        contract_id = event.contract_id.strip()
        if not contract_id:
            raise ValueError("BetEvent.contract_id must be non-empty.")
        if contract_id in self._released_contract_ids:
            raise ValueError(
                f"Observed bet for already released contract '{contract_id}'. "
                "This indicates checkout released the contract too early."
            )

        answer_text = self._truncate(event.answer_text.strip(), self.config.max_bet_chars_per_event)
        question = self._truncate_optional(
            event.contract_question,
            self.config.max_bet_chars_per_event,
        )

        normalized = event.model_copy(
            update={
                "contract_id": contract_id,
                "answer_text": answer_text,
                "contract_question": question,
            }
        )

        self._seen_bet_ids.add(normalized.bet_id)
        self._bets_ledger_by_contract.setdefault(contract_id, []).append(normalized)
        if contract_id not in self._released_contract_ids:
            self._pending_contract_ids.add(contract_id)

    def refresh_comments(
        self,
        *,
        user_id: str,
        as_of_time: datetime,
        fetch_comments: FetchCommentsFn,
    ) -> int:
        self._validate_as_of_time(as_of_time)
        rows = fetch_comments(
            user_id=user_id,
            cursor=self._comments_cursor,
            as_of_time=as_of_time,
            limit=self.config.comment_fetch_limit,
        )
        if not rows:
            return 0

        ordered = sorted(rows, key=lambda row: (row.created_time, row.comment_id))
        ingested = 0
        latest_time: datetime | None = self._comments_cursor.last_seen_time
        latest_id: str | None = self._comments_cursor.last_seen_id

        for row in ordered:
            if row.user_id != user_id:
                raise ValueError(
                    f"CommentEvent user mismatch: expected '{user_id}', got '{row.user_id}'."
                )
            self._validate_event_time(row.created_time, as_of_time=as_of_time, event_name="comment")

            if row.comment_id in self._seen_comment_ids:
                continue

            contract_id = row.contract_id.strip()
            if not contract_id:
                raise ValueError(f"Comment '{row.comment_id}' is missing contract_id.")

            text = self._truncate(row.text.strip(), self.config.max_comment_chars_per_event)
            normalized = row.model_copy(
                update={
                    "contract_id": contract_id,
                    "text": text,
                }
            )

            self._seen_comment_ids.add(normalized.comment_id)
            if contract_id in self._released_contract_ids:
                # Released contracts are already future-safe under the bets-driven gate,
                # so late-arriving comments can bypass Layer 1 and go directly to Layer 2.
                self._safe_comments_buffer.append(normalized)
            else:
                self._comments_ledger_by_contract.setdefault(contract_id, []).append(normalized)
                self._pending_contract_ids.add(contract_id)

            latest_time = normalized.created_time
            latest_id = normalized.comment_id
            ingested += 1

        if latest_time is not None:
            self._comments_cursor = CommentCursor(last_seen_time=latest_time, last_seen_id=latest_id)
        return ingested

    def run_maintenance_cycle_if_due(
        self,
        *,
        user_id: str,
        as_of_time: datetime,
        lookup_next_bet_time: NextBetLookupFn,
        force: bool = False,
    ) -> bool:
        self._validate_as_of_time(as_of_time)
        if not force and (self._step_index % self.config.checkout_every_k_steps != 0):
            return False

        self.checkout_future_safe_contracts(
            user_id=user_id,
            as_of_time=as_of_time,
            lookup_next_bet_time=lookup_next_bet_time,
        )
        self.maybe_compact()
        self._last_cycle_step = self._step_index
        return True

    def ingest_round(
        self,
        *,
        user_id: str,
        as_of_time: datetime,
        observed_bet: BetEvent,
        fetch_comments: FetchCommentsFn,
        lookup_next_bet_time: NextBetLookupFn,
        force_maintenance: bool = False,
    ) -> CompactorSnapshot:
        """Single-call round ingestion entrypoint for experiment loops."""

        self.observe_bet(event=observed_bet, as_of_time=as_of_time)
        self.refresh_comments(
            user_id=user_id,
            as_of_time=as_of_time,
            fetch_comments=fetch_comments,
        )
        self.run_maintenance_cycle_if_due(
            user_id=user_id,
            as_of_time=as_of_time,
            lookup_next_bet_time=lookup_next_bet_time,
            force=force_maintenance,
        )
        return self.snapshot()

    def ingest_round_from_session(
        self,
        *,
        session: Session,
        user_id: str,
        as_of_time: datetime,
        observed_bet: BetEvent,
        force_maintenance: bool = False,
    ) -> CompactorSnapshot:
        """Session-backed ingestion helper that owns compactor DB reads."""

        return self.ingest_round(
            user_id=user_id,
            as_of_time=as_of_time,
            observed_bet=observed_bet,
            fetch_comments=lambda *, user_id, cursor, as_of_time, limit: self.fetch_comments_from_session(
                session=session,
                user_id=user_id,
                cursor=cursor,
                as_of_time=as_of_time,
                limit=limit,
            ),
            lookup_next_bet_time=lambda *, user_id, contract_ids, after_time: self.lookup_next_bet_time_by_contract_from_session(
                session=session,
                user_id=user_id,
                contract_ids=contract_ids,
                after_time=after_time,
            ),
            force_maintenance=force_maintenance,
        )

    @staticmethod
    def build_observed_bet_event(
        *,
        bet_id: str,
        user_id: str,
        contract_id: str,
        created_time: datetime,
        answer_text: str,
        amount: float | None = None,
        outcome: str | None = None,
        contract_question: str | None = None,
    ) -> BetEvent:
        return BetEvent(
            bet_id=bet_id,
            user_id=user_id,
            contract_id=contract_id,
            created_time=created_time,
            answer_text=answer_text,
            amount=amount,
            outcome=outcome,
            contract_question=contract_question,
        )

    @staticmethod
    def fetch_comments_from_session(
        *,
        session: Session,
        user_id: str,
        cursor: CommentCursor,
        as_of_time: datetime,
        limit: int,
    ) -> list[CommentEvent]:
        query_limit = max(1, int(limit))
        conditions = [
            CommentTable.user_id == user_id,
            CommentTable.created_time < as_of_time,
        ]
        if cursor.last_seen_time is not None:
            tie_breaker = cursor.last_seen_id or ""
            conditions.append(
                or_(
                    CommentTable.created_time > cursor.last_seen_time,
                    and_(
                        CommentTable.created_time == cursor.last_seen_time,
                        CommentTable.id > tie_breaker,
                    ),
                )
            )

        rows = session.execute(
            select(
                CommentTable.id,
                CommentTable.user_id,
                CommentTable.contract_id,
                CommentTable.created_time,
                CommentTable.text,
            )
            .where(and_(*conditions))
            .order_by(CommentTable.created_time.asc(), CommentTable.id.asc())
            .limit(query_limit)
        ).all()

        events: list[CommentEvent] = []
        for row in rows:
            contract_id = (row.contract_id or "").strip()
            if not contract_id:
                raise ValueError(
                    f"Comment '{row.id}' for user '{user_id}' is missing contract_id."
                )
            events.append(
                CommentEvent(
                    comment_id=row.id,
                    user_id=row.user_id,
                    contract_id=contract_id,
                    created_time=row.created_time,
                    text=(row.text or ""),
                )
            )
        return events

    @staticmethod
    def lookup_next_bet_time_by_contract_from_session(
        *,
        session: Session,
        user_id: str,
        contract_ids: list[str],
        after_time: datetime,
    ) -> dict[str, datetime | None]:
        if not contract_ids:
            return {}

        unique_contract_ids = sorted({contract_id for contract_id in contract_ids if contract_id})
        if not unique_contract_ids:
            return {}

        rows = session.execute(
            select(
                BetTable.contract_id,
                func.min(BetTable.created_time).label("next_bet_time"),
            )
            .where(
                and_(
                    BetTable.user_id == user_id,
                    BetTable.contract_id.in_(unique_contract_ids),
                    BetTable.created_time > after_time,
                )
            )
            .group_by(BetTable.contract_id)
        ).all()

        next_times: dict[str, datetime | None] = {
            contract_id: None for contract_id in unique_contract_ids
        }
        for row in rows:
            next_times[row.contract_id] = row.next_bet_time
        return next_times

    def checkout_future_safe_contracts(
        self,
        *,
        user_id: str,
        as_of_time: datetime,
        lookup_next_bet_time: NextBetLookupFn,
    ) -> int:
        self._validate_as_of_time(as_of_time)
        candidates = sorted(self._candidate_contract_ids())
        if not candidates:
            return 0

        released = 0
        for batch in self._chunked(candidates, self.config.checkout_contract_batch_size):
            next_by_contract = lookup_next_bet_time(
                user_id=user_id,
                contract_ids=batch,
                after_time=as_of_time,
            )
            for contract_id in batch:
                next_time = next_by_contract.get(contract_id)
                if next_time is None:
                    self._release_contract(contract_id)
                    released += 1
                    continue

                if next_time <= as_of_time:
                    raise ValueError(
                        f"next_bet_time_by_contract returned non-future value for contract "
                        f"'{contract_id}': {next_time.isoformat()} <= {as_of_time.isoformat()}."
                    )
                self._pending_contract_ids.add(contract_id)
        return released

    def maybe_compact(self) -> None:
        if len(self._safe_bets_buffer) >= self.config.bets_compact_count_threshold:
            compacted = self._compact_bets()
            self._bets_memory = compacted
            self._safe_bets_buffer.clear()

        comments_chars = sum(len(event.text) for event in self._safe_comments_buffer)
        should_compact_comments = (
            len(self._safe_comments_buffer) >= self.config.comments_compact_count_threshold
            or comments_chars >= self.config.comments_compact_chars_threshold
        )
        if should_compact_comments:
            compacted = self._compact_comments()
            self._comments_memory = compacted
            self._safe_comments_buffer.clear()

    def snapshot(self) -> CompactorSnapshot:
        return CompactorSnapshot(
            step_index=self._step_index,
            current_as_of_time=self._current_as_of_time,
            last_cycle_step=self._last_cycle_step,
            ledger_bets_count=sum(len(v) for v in self._bets_ledger_by_contract.values()),
            ledger_comments_count=sum(len(v) for v in self._comments_ledger_by_contract.values()),
            safe_bets_buffer_count=len(self._safe_bets_buffer),
            safe_comments_buffer_count=len(self._safe_comments_buffer),
            bets_memory_chars=len(self._bets_memory),
            comments_memory_chars=len(self._comments_memory),
            pending_contract_count=len(self._pending_contract_ids),
            released_contract_count=len(self._released_contract_ids),
            round_compactor_total_tokens=int(self._round_compactor_total_tokens),
            lifetime_compactor_total_tokens=int(self._lifetime_compactor_total_tokens),
            round_compactor_calls=int(self._round_compactor_calls),
            lifetime_compactor_calls=int(self._lifetime_compactor_calls),
            comments_cursor=self._comments_cursor,
        )

    def _compact_bets(self) -> str:
        events = list(self._safe_bets_buffer)
        if not events:
            return self._bets_memory

        prompt = self._build_compaction_prompt(
            template=_BETS_COMPACTION_PROMPT_TEMPLATE,
            current_memory=self._bets_memory,
            events=[self._serialize_bet_event(event) for event in events],
            max_chars=self.config.max_memory_chars_bets,
        )
        return self._compact_with_llm(
            prompt=prompt,
            stream_name="bets",
            max_chars=self.config.max_memory_chars_bets,
            llm_max_tokens=self.config.llm_max_tokens_bets,
        )

    def _compact_comments(self) -> str:
        events = list(self._safe_comments_buffer)
        if not events:
            return self._comments_memory

        prompt = self._build_compaction_prompt(
            template=_COMMENTS_COMPACTION_PROMPT_TEMPLATE,
            current_memory=self._comments_memory,
            events=[self._serialize_comment_event(event) for event in events],
            max_chars=self.config.max_memory_chars_comments,
        )
        return self._compact_with_llm(
            prompt=prompt,
            stream_name="comments",
            max_chars=self.config.max_memory_chars_comments,
            llm_max_tokens=self.config.llm_max_tokens_comments,
        )

    def _compact_with_llm(
        self,
        *,
        prompt: str,
        stream_name: str,
        max_chars: int,
        llm_max_tokens: int | None,
    ) -> str:
        response, token_usage = self._generate_compactor_text(
            prompt=prompt,
            llm_max_tokens=llm_max_tokens,
        )
        usage_total_tokens = self._resolve_token_total_tokens(
            raw_usage=token_usage,
            prompt=prompt,
            response=response,
        )
        self._round_compactor_total_tokens += int(usage_total_tokens)
        self._lifetime_compactor_total_tokens += int(usage_total_tokens)
        self._round_compactor_calls += 1
        self._lifetime_compactor_calls += 1

        compacted = (response or "").strip()
        if not compacted:
            raise ValueError(f"Compaction LLM returned empty output for {stream_name}.")
        if len(compacted) > max_chars:
            raise ValueError(
                f"Compaction output too large for {stream_name}: "
                f"{len(compacted)} > {max_chars} chars."
            )
        return compacted

    def _generate_compactor_text(
        self,
        *,
        prompt: str,
        llm_max_tokens: int | None,
    ) -> tuple[str, Optional[Mapping[str, Any]]]:
        usage_client = getattr(self._llm, "generate_with_usage", None)
        if callable(usage_client):
            text, usage = usage_client(prompt, max_tokens=llm_max_tokens)
            if isinstance(usage, Mapping):
                return str(text or ""), usage
            return str(text or ""), None
        return self._llm.generate(prompt, max_tokens=llm_max_tokens), None

    @staticmethod
    def _coerce_nonnegative_int(value: Any) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return 0
        return max(0, parsed)

    @classmethod
    def _estimate_text_tokens(cls, value: Any) -> int:
        text = str(value or "")
        if not text:
            return 0
        safe_chars_per_token = max(1, int(_TOKEN_EST_CHARS_PER_TOKEN))
        return max(1, len(text) // safe_chars_per_token)

    @classmethod
    def _resolve_token_total_tokens(
        cls,
        *,
        raw_usage: Optional[Mapping[str, Any]],
        prompt: str,
        response: str,
    ) -> int:
        if isinstance(raw_usage, Mapping):
            total_tokens = cls._coerce_nonnegative_int(raw_usage.get("total_tokens"))
            if total_tokens <= 0:
                input_tokens = cls._coerce_nonnegative_int(raw_usage.get("input_tokens"))
                output_tokens = cls._coerce_nonnegative_int(raw_usage.get("output_tokens"))
                if input_tokens > 0 or output_tokens > 0:
                    total_tokens = input_tokens + output_tokens
            if total_tokens > 0:
                return int(total_tokens)
        prompt_tokens = cls._estimate_text_tokens(prompt)
        output_tokens = cls._estimate_text_tokens(response)
        return int(prompt_tokens + output_tokens)

    @staticmethod
    def _build_compaction_prompt(
        *,
        template: str,
        current_memory: str,
        events: list[dict[str, str | float | None]],
        max_chars: int,
    ) -> str:
        events_text = json.dumps(events, ensure_ascii=False, indent=2)
        return template.format(
            max_chars=max_chars,
            current_memory=current_memory.strip(),
            events=events_text,
        )

    def _release_contract(self, contract_id: str) -> None:
        bet_events = self._bets_ledger_by_contract.pop(contract_id, [])
        comment_events = self._comments_ledger_by_contract.pop(contract_id, [])

        if bet_events:
            self._safe_bets_buffer.extend(bet_events)
        if comment_events:
            self._safe_comments_buffer.extend(comment_events)

        self._pending_contract_ids.discard(contract_id)
        self._released_contract_ids.add(contract_id)

    def _candidate_contract_ids(self) -> set[str]:
        return (
            set(self._bets_ledger_by_contract.keys())
            | set(self._comments_ledger_by_contract.keys())
            | set(self._pending_contract_ids)
        ) - self._released_contract_ids

    def _validate_as_of_time(self, as_of_time: datetime) -> None:
        if self._current_as_of_time is None:
            raise ValueError("begin_round must be called before compactor operations.")
        if as_of_time != self._current_as_of_time:
            raise ValueError(
                f"as_of_time mismatch for compactor operation: expected "
                f"{self._current_as_of_time.isoformat()}, got {as_of_time.isoformat()}."
            )

    @staticmethod
    def _validate_event_time(
        event_time: datetime,
        *,
        as_of_time: datetime,
        event_name: str,
    ) -> None:
        if event_time > as_of_time:
            raise ValueError(
                f"{event_name} event time {event_time.isoformat()} exceeds as_of_time "
                f"{as_of_time.isoformat()}."
            )

    @staticmethod
    def _truncate(value: str, max_chars: int) -> str:
        if len(value) <= max_chars:
            return value
        return value[:max_chars]

    @classmethod
    def _truncate_optional(cls, value: str | None, max_chars: int) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            return None
        return cls._truncate(trimmed, max_chars)

    @staticmethod
    def _serialize_bet_event(event: BetEvent) -> dict[str, str | float | None]:
        return {
            "bet_id": event.bet_id,
            "contract_id": event.contract_id,
            "created_time": event.created_time.isoformat(),
            "answer_text": event.answer_text,
            "amount": event.amount,
            "outcome": event.outcome,
            "contract_question": event.contract_question,
        }

    @staticmethod
    def _serialize_comment_event(event: CommentEvent) -> dict[str, str | float | None]:
        return {
            "comment_id": event.comment_id,
            "contract_id": event.contract_id,
            "created_time": event.created_time.isoformat(),
            "text": event.text,
        }

    @staticmethod
    def _chunked(values: list[str], size: int) -> list[list[str]]:
        return [values[i : i + size] for i in range(0, len(values), size)]

__all__ = [
    "BetEvent",
    "CommentCursor",
    "CommentEvent",
    "CompactorConfig",
    "CompactorSnapshot",
    "CompactorLLMClient",
    "FetchCommentsFn",
    "NextBetLookupFn",
    "UserContextCompactor",
]
