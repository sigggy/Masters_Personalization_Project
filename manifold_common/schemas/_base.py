"""Shared SQLAlchemy base class and re-exported utilities for schema modules."""

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeMeta, declarative_base

Base: DeclarativeMeta = declarative_base()

__all__ = [
    "Base",
    "ARRAY",
    "Boolean", 
    "Column",
    "DateTime",
    "ForeignKey",
    "Index",
    "Integer",
    "Numeric",
    "String",
    "Text",
    "func",
    "text",
    "JSONB",
]
