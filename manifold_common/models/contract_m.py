from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)


class ContractClean(BaseModel):
    """Optimized cleaned contract for ML training / ETL use."""

    model_config = ConfigDict(populate_by_name=True)

    # ---- Identity ----
    id: str
    slug: str

    # ---- Creator metadata ----
    creator_id: str = Field(alias="creatorId")
    creator_name: str = Field(alias="creatorName")
    creator_username: str = Field(alias="creatorUsername")

    # ---- Core market descriptor ----
    question: str
    description_raw: Optional[str] = Field(default=None, alias="description")

    visibility: str
    token: str = Field(default="MANA")

    # ---- Market mechanics ----
    outcome_type: Optional[str] = Field(default=None, alias="outcomeType")
    mechanism: Optional[str] = None

    # ---- Timestamps ----
    created_time: datetime = Field(alias="createdTime")
    last_updated_time: datetime = Field(alias="lastUpdatedTime")
    close_time: Optional[datetime] = Field(default=None, alias="closeTime")
    last_bet_time: Optional[datetime] = Field(default=None, alias="lastBetTime")
    last_comment_time: Optional[datetime] = Field(default=None, alias="lastCommentTime")

    # ---- Resolution ----
    is_resolved: bool = Field(alias="isResolved")
    resolution: Optional[str] = None
    resolution_probability: Optional[float] = Field(
        default=None, alias="resolutionProbability"
    )
    resolution_time: Optional[datetime] = Field(default=None, alias="resolutionTime")

    # ---- Traction / metrics ----
    volume: float
    volume_24h: Optional[float] = Field(default=None, alias="volume24Hours")
    popularity_score: Optional[float] = Field(default=None, alias="popularityScore")
    view_count: Optional[float] = Field(default=None, alias="viewCount")
    unique_bettor_count: int = Field(alias="uniqueBettorCount")

    # ---- Misc ----
    deleted: Optional[bool] = None
    group_slugs: Optional[List[str]] = Field(default=None, alias="groupSlugs")

    # ---- Ingestion metadata ----
    collected_at: datetime

    @classmethod
    def from_payload(cls, payload: dict, *, collected_at: datetime) -> "ContractClean":
        data = dict(payload)

        # Some list endpoints omit visibility; default to public for staging.
        if "visibility" not in data or data.get("visibility") is None:
            data["visibility"] = "public"

        # convert timestamps
        for field in (
            "createdTime",
            "lastUpdatedTime",
            "closeTime",
            "lastBetTime",
            "lastCommentTime",
            "resolutionTime",
        ):
            if field in data:
                data[field] = cls._convert_ms(data.get(field))

        # numeric coercion where needed
        for f in (
            "volume",
            "volume24Hours",
            "popularityScore",
            "viewCount",
            "resolutionProbability",
        ):
            if f in data and data[f] is not None:
                data[f] = float(data[f])

        # group slugs normalization
        data["groupSlugs"] = cls._ensure_group_slugs(data.get("groupSlugs"))

        # description flattening (store plain text)
        desc = data.get("description")
        if isinstance(desc, dict):
            data["description"] = cls._extract_text_from_json(desc)

        # enforce timezone
        data["collected_at"] = cls._ensure_tz(collected_at)

        return cls.model_validate(data)

    # ---------------- helpers ---------------
    def to_db_dict(self) -> dict:
        return self.model_dump(by_alias=False)

    @staticmethod
    def _convert_ms(value: Optional[int | float | datetime]) -> Optional[datetime]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        # Manifold uses 9999-12-31 (253402300000000 ms) as an "infinite" sentinel.
        if isinstance(value, (int, float)) and value >= 253402300000000:
            return None
        try:
            return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"invalid timestamp value {value}") from exc

    @staticmethod
    def _ensure_tz(value: datetime) -> datetime:
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

    @staticmethod
    def _ensure_group_slugs(value: Any) -> Optional[List[str]]:
        if value is None:
            return None
        if isinstance(value, list):
            return [str(v) for v in value]
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        return None

    @staticmethod
    def _extract_text_from_json(desc_json: dict) -> str:
        pieces = []
        def visit(node):
            if isinstance(node, dict):
                if node.get("type") == "text":
                    txt = node.get("text")
                    if isinstance(txt, str):
                        pieces.append(txt)
                for child in node.get("content") or []:
                    visit(child)
            elif isinstance(node, list):
                for child in node:
                    visit(child)
        visit(desc_json)
        return " ".join(pieces).strip()
