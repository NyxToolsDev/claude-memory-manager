"""Shared fixtures for claude-memory-manager tests."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from claude_memory.config import Config
from claude_memory.core.embedder import Embedder
from claude_memory.parsers.jsonl_parser import ParsedMessage, ParsedSession
from claude_memory.storage.database import Database
from claude_memory.storage.models import Memory


@pytest.fixture()
def tmp_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for test files."""
    return tmp_path


@pytest.fixture()
def config(tmp_dir: Path) -> Config:
    """Provide a test configuration with temp database path."""
    return Config(
        database_path=tmp_dir / "test_memory.db",
        claude_sessions_path=tmp_dir / "sessions",
        embedding_provider="local",
        max_context_tokens=2000,
        embedding_dimension=384,
    )


@pytest.fixture()
def db(config: Config) -> Database:
    """Provide a fresh test database."""
    database = Database(config.database_path)
    _ = database.conn  # Initialize schema
    yield database
    database.close()


@pytest.fixture()
def embedder(config: Config) -> Embedder:
    """Provide an embedder (will use stub provider in tests)."""
    return Embedder(config)


@pytest.fixture()
def sample_session() -> ParsedSession:
    """Provide a sample parsed session for testing."""
    return ParsedSession(
        session_id="test-session-001",
        project_path="/home/user/projects/my-app",
        messages=[
            ParsedMessage(
                role="human",
                content="Can you set up authentication for this Express app?",
                timestamp=datetime(2025, 6, 15, 10, 0, 0),
            ),
            ParsedMessage(
                role="assistant",
                content=(
                    "I'll use passport.js with JWT because it's the most flexible "
                    "authentication framework for Express. Let me set up the auth module.\n\n"
                    "First, I'll create the auth middleware that validates JWT tokens. "
                    "The JWT secret should come from an environment variable for security."
                ),
                timestamp=datetime(2025, 6, 15, 10, 0, 30),
                files_written=["src/middleware/auth.ts"],
                files_edited=["src/app.ts"],
            ),
            ParsedMessage(
                role="human",
                content="The login endpoint is returning a 500 error",
                timestamp=datetime(2025, 6, 15, 10, 5, 0),
            ),
            ParsedMessage(
                role="assistant",
                content=(
                    "The bug was caused by a missing await on the bcrypt.compare() call. "
                    "The root cause is that bcrypt.compare returns a Promise, and without "
                    "await the comparison always returned a truthy Promise object. "
                    "This fixes the login authentication flow."
                ),
                timestamp=datetime(2025, 6, 15, 10, 5, 30),
                files_edited=["src/routes/auth.ts"],
            ),
        ],
        started_at=datetime(2025, 6, 15, 10, 0, 0),
        ended_at=datetime(2025, 6, 15, 10, 5, 30),
        files_touched={"src/middleware/auth.ts", "src/app.ts", "src/routes/auth.ts"},
        log_path="/home/user/.claude/projects/abc123/sessions/test-session-001.jsonl",
    )


@pytest.fixture()
def sample_memory() -> Memory:
    """Provide a sample memory for testing."""
    return Memory(
        id="mem-001",
        session_id="test-session-001",
        project_path="/home/user/projects/my-app",
        category="decision",
        content=(
            "Using passport.js with JWT for authentication because it's the most "
            "flexible framework for Express."
        ),
        context="User asked: Can you set up authentication? | Project: /home/user/projects/my-app",
        importance=0.8,
        file_paths=["src/middleware/auth.ts", "src/app.ts"],
        created_at=datetime(2025, 6, 15, 10, 0, 30),
    )


@pytest.fixture()
def sample_jsonl_file(tmp_dir: Path) -> Path:
    """Create a sample JSONL session log file."""
    sessions_dir = tmp_dir / "sessions" / "abc123" / "sessions"
    sessions_dir.mkdir(parents=True)

    log_path = sessions_dir / "test-session-001.jsonl"
    entries = [
        {
            "role": "human",
            "content": "Set up a React component for user profile",
            "timestamp": "2025-06-15T10:00:00",
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "I'll create a UserProfile component using React hooks. "
                        "I decided to use React Query for data fetching because "
                        "it handles caching and background updates automatically."
                    ),
                },
                {
                    "type": "tool_use",
                    "name": "Write",
                    "input": {"file_path": "src/components/UserProfile.tsx"},
                },
            ],
            "timestamp": "2025-06-15T10:01:00",
        },
        {
            "role": "human",
            "content": "The profile page is showing stale data after updates",
            "timestamp": "2025-06-15T10:05:00",
        },
        {
            "role": "assistant",
            "content": (
                "The problem was that the React Query cache wasn't being invalidated "
                "after mutations. The fix is to call queryClient.invalidateQueries() "
                "after the update mutation completes. This resolves the stale data issue."
            ),
            "timestamp": "2025-06-15T10:06:00",
        },
    ]

    with open(log_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

    return log_path
