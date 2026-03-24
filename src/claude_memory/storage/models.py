"""Data models for Claude Memory Manager.

These Pydantic models define the shape of data stored in and retrieved from
the SQLite database. They serve as the canonical data types used across
the entire application.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MemoryCategory = Literal[
    "decision",
    "code_change",
    "bug_fix",
    "config",
    "error_resolution",
    "preference",
    "discussion",
]

VALID_CATEGORIES: tuple[str, ...] = (
    "decision",
    "code_change",
    "bug_fix",
    "config",
    "error_resolution",
    "preference",
    "discussion",
)


class Session(BaseModel):
    """Represents a single Claude Code conversation session."""

    id: str
    project_path: str
    started_at: datetime | None = None
    ended_at: datetime | None = None
    indexed_at: datetime | None = None
    log_path: str | None = None
    summary: str | None = None


class Memory(BaseModel):
    """A single extracted memory from a session.

    Memories are the atomic units of knowledge stored by the system.
    Each captures one decision, change, fix, or other noteworthy event
    from a Claude Code session.
    """

    id: str
    session_id: str | None = None
    project_path: str
    category: MemoryCategory
    content: str
    context: str | None = None
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    file_paths: list[str] = Field(default_factory=list)
    embedding: bytes | None = None
    created_at: datetime | None = None
    accessed_at: datetime | None = None
    access_count: int = 0
    relevance_score: float | None = None  # Set during retrieval, not stored

    @field_validator("file_paths", mode="before")
    @classmethod
    def parse_file_paths(cls, v: str | list[str] | None) -> list[str]:
        """Accept file_paths as a JSON string or list."""
        if v is None:
            return []
        if isinstance(v, str):
            try:
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return [str(item) for item in parsed]
            except (json.JSONDecodeError, TypeError):
                return [v] if v else []
        return list(v)


class Project(BaseModel):
    """Tracks a project directory and its indexing state."""

    path: str
    name: str | None = None
    last_indexed_at: datetime | None = None
    memory_count: int = 0


class SearchResult(BaseModel):
    """A memory with its relevance score from a search operation."""

    memory: Memory
    score: float = Field(ge=0.0, le=1.0)
    match_type: Literal["semantic", "keyword", "hybrid"] = "hybrid"


class ContextSummary(BaseModel):
    """A generated context summary for a project."""

    project_path: str
    summary: str
    memory_count: int
    categories: dict[str, int] = Field(default_factory=dict)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    token_estimate: int = 0


class MemoryStats(BaseModel):
    """Aggregate statistics about the memory database."""

    total_memories: int = 0
    total_sessions: int = 0
    total_projects: int = 0
    by_category: dict[str, int] = Field(default_factory=dict)
    by_project: dict[str, int] = Field(default_factory=dict)
    database_size_bytes: int = 0
    oldest_memory: datetime | None = None
    newest_memory: datetime | None = None
