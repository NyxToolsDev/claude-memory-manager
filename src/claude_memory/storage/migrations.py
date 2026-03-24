"""Schema migrations for the SQLite memory database.

Manages database schema versioning and applies migrations in order.
Each migration is idempotent — safe to run multiple times.
"""

from __future__ import annotations

import sqlite3
from typing import Callable

Migration = Callable[[sqlite3.Connection], None]

MIGRATIONS: list[tuple[int, str, Migration]] = []


def _register(version: int, description: str) -> Callable[[Migration], Migration]:
    """Decorator to register a migration function."""
    def decorator(fn: Migration) -> Migration:
        MIGRATIONS.append((version, description, fn))
        return fn
    return decorator


@_register(1, "Initial schema — sessions, memories, projects, FTS5")
def _migration_001(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            project_path TEXT NOT NULL,
            started_at DATETIME,
            ended_at DATETIME,
            indexed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            log_path TEXT,
            summary TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_sessions_project
            ON sessions(project_path);

        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            session_id TEXT REFERENCES sessions(id),
            project_path TEXT NOT NULL,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            context TEXT,
            importance REAL DEFAULT 0.5,
            file_paths TEXT,
            embedding BLOB,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            accessed_at DATETIME,
            access_count INTEGER DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_memories_project
            ON memories(project_path);
        CREATE INDEX IF NOT EXISTS idx_memories_category
            ON memories(category);
        CREATE INDEX IF NOT EXISTS idx_memories_importance
            ON memories(importance DESC);
        CREATE INDEX IF NOT EXISTS idx_memories_created
            ON memories(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_memories_session
            ON memories(session_id);

        CREATE TABLE IF NOT EXISTS projects (
            path TEXT PRIMARY KEY,
            name TEXT,
            last_indexed_at DATETIME,
            memory_count INTEGER DEFAULT 0
        );
    """)

    # FTS5 virtual table — must be created outside executescript for some SQLite builds
    try:
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content, context, category,
                content='memories',
                content_rowid='rowid'
            );
        """)
    except sqlite3.OperationalError:
        # FTS5 may already exist
        pass

    conn.executescript("""
        -- Trigger: keep FTS in sync on INSERT
        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, context, category)
            VALUES (new.rowid, new.content, new.context, new.category);
        END;

        -- Trigger: keep FTS in sync on DELETE
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, context, category)
            VALUES ('delete', old.rowid, old.content, old.context, old.category);
        END;

        -- Trigger: keep FTS in sync on UPDATE
        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, context, category)
            VALUES ('delete', old.rowid, old.content, old.context, old.category);
            INSERT INTO memories_fts(rowid, content, context, category)
            VALUES (new.rowid, new.content, new.context, new.category);
        END;

        -- Schema version tracking
        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            description TEXT,
            applied_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    """)


def get_current_version(conn: sqlite3.Connection) -> int:
    """Return the current schema version, or 0 if uninitialized."""
    try:
        cursor = conn.execute("SELECT MAX(version) FROM schema_version")
        row = cursor.fetchone()
        return row[0] if row and row[0] is not None else 0
    except sqlite3.OperationalError:
        return 0


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply all pending migrations and return the new schema version.

    Returns:
        The schema version after all migrations have been applied.
    """
    current = get_current_version(conn)
    applied = 0

    for version, description, migrate_fn in sorted(MIGRATIONS, key=lambda m: m[0]):
        if version > current:
            migrate_fn(conn)
            conn.execute(
                "INSERT INTO schema_version (version, description) VALUES (?, ?)",
                (version, description),
            )
            conn.commit()
            applied += 1

    return get_current_version(conn)
