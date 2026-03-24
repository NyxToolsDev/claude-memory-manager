"""SQLite database layer with FTS5 full-text search.

Provides a clean interface for storing and querying memories, sessions,
and projects. All SQL is contained in this module — the rest of the
application works with Pydantic models.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from claude_memory.storage.migrations import apply_migrations
from claude_memory.storage.models import (
    Memory,
    MemoryStats,
    Project,
    Session,
)


class Database:
    """SQLite database for persistent memory storage.

    Provides CRUD operations for sessions, memories, and projects,
    plus full-text search via FTS5.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        """Lazy-initialize and return the database connection."""
        if self._conn is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            apply_migrations(self._conn)
        return self._conn

    def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ── Sessions ──────────────────────────────────────────────────────

    def upsert_session(self, session: Session) -> None:
        """Insert or update a session record."""
        self.conn.execute(
            """
            INSERT INTO sessions (id, project_path, started_at, ended_at, indexed_at, log_path, summary)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                ended_at = excluded.ended_at,
                indexed_at = excluded.indexed_at,
                summary = excluded.summary
            """,
            (
                session.id,
                session.project_path,
                session.started_at.isoformat() if session.started_at else None,
                session.ended_at.isoformat() if session.ended_at else None,
                session.indexed_at.isoformat() if session.indexed_at else datetime.utcnow().isoformat(),
                session.log_path,
                session.summary,
            ),
        )
        self.conn.commit()

    def get_session(self, session_id: str) -> Session | None:
        """Retrieve a session by ID."""
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def session_exists(self, session_id: str) -> bool:
        """Check if a session has already been indexed."""
        row = self.conn.execute(
            "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return row is not None

    def list_sessions(
        self, project_path: str | None = None, limit: int = 50
    ) -> list[Session]:
        """List sessions, optionally filtered by project."""
        if project_path:
            rows = self.conn.execute(
                "SELECT * FROM sessions WHERE project_path = ? ORDER BY started_at DESC LIMIT ?",
                (project_path, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_session(r) for r in rows]

    # ── Memories ──────────────────────────────────────────────────────

    def insert_memory(self, memory: Memory) -> None:
        """Insert a new memory record."""
        self.conn.execute(
            """
            INSERT INTO memories
                (id, session_id, project_path, category, content, context,
                 importance, file_paths, embedding, created_at, accessed_at, access_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.id,
                memory.session_id,
                memory.project_path,
                memory.category,
                memory.content,
                memory.context,
                memory.importance,
                json.dumps(memory.file_paths),
                memory.embedding,
                (memory.created_at or datetime.utcnow()).isoformat(),
                memory.accessed_at.isoformat() if memory.accessed_at else None,
                memory.access_count,
            ),
        )
        self.conn.commit()
        self._update_project_count(memory.project_path)

    def insert_memories_batch(self, memories: list[Memory]) -> int:
        """Insert multiple memories in a single transaction.

        Returns:
            Number of memories successfully inserted.
        """
        inserted = 0
        with self.conn:
            for memory in memories:
                try:
                    self.conn.execute(
                        """
                        INSERT INTO memories
                            (id, session_id, project_path, category, content, context,
                             importance, file_paths, embedding, created_at, accessed_at, access_count)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            memory.id,
                            memory.session_id,
                            memory.project_path,
                            memory.category,
                            memory.content,
                            memory.context,
                            memory.importance,
                            json.dumps(memory.file_paths),
                            memory.embedding,
                            (memory.created_at or datetime.utcnow()).isoformat(),
                            memory.accessed_at.isoformat() if memory.accessed_at else None,
                            memory.access_count,
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    continue  # Skip duplicates
        # Update project counts for all affected projects
        projects = {m.project_path for m in memories}
        for proj in projects:
            self._update_project_count(proj)
        return inserted

    def get_memory(self, memory_id: str) -> Memory | None:
        """Retrieve a single memory by ID."""
        row = self.conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_memory(row)

    def search_fts(
        self,
        query: str,
        project_path: str | None = None,
        category: str | None = None,
        limit: int = 10,
    ) -> list[Memory]:
        """Full-text search using FTS5.

        Returns memories ranked by FTS5 relevance with optional
        project and category filters.
        """
        # Build the FTS query — escape special characters
        fts_query = query.replace('"', '""')

        if project_path and category:
            rows = self.conn.execute(
                """
                SELECT m.*, rank
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.project_path = ?
                  AND m.category = ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, project_path, category, limit),
            ).fetchall()
        elif project_path:
            rows = self.conn.execute(
                """
                SELECT m.*, rank
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.project_path = ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, project_path, limit),
            ).fetchall()
        elif category:
            rows = self.conn.execute(
                """
                SELECT m.*, rank
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.category = ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, category, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT m.*, rank
                FROM memories_fts fts
                JOIN memories m ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

        return [self._row_to_memory(r) for r in rows]

    def get_memories_by_project(
        self,
        project_path: str,
        category: str | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Retrieve all memories for a project, ordered by importance and recency."""
        if category:
            rows = self.conn.execute(
                """
                SELECT * FROM memories
                WHERE project_path = ? AND category = ?
                ORDER BY importance DESC, created_at DESC
                LIMIT ?
                """,
                (project_path, category, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM memories
                WHERE project_path = ?
                ORDER BY importance DESC, created_at DESC
                LIMIT ?
                """,
                (project_path, limit),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memories_with_embeddings(
        self,
        project_path: str | None = None,
        category: str | None = None,
        limit: int = 500,
    ) -> list[Memory]:
        """Retrieve memories that have embeddings, for semantic search."""
        conditions: list[str] = ["embedding IS NOT NULL"]
        params: list[object] = []

        if project_path:
            conditions.append("project_path = ?")
            params.append(project_path)
        if category:
            conditions.append("category = ?")
            params.append(category)

        where_clause = " AND ".join(conditions)
        params.append(limit)

        rows = self.conn.execute(
            f"SELECT * FROM memories WHERE {where_clause} LIMIT ?",
            params,
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def update_embedding(self, memory_id: str, embedding: bytes) -> None:
        """Update the embedding for an existing memory."""
        self.conn.execute(
            "UPDATE memories SET embedding = ? WHERE id = ?",
            (embedding, memory_id),
        )
        self.conn.commit()

    def record_access(self, memory_id: str) -> None:
        """Record that a memory was accessed (for relevance tracking)."""
        self.conn.execute(
            """
            UPDATE memories
            SET accessed_at = ?, access_count = access_count + 1
            WHERE id = ?
            """,
            (datetime.utcnow().isoformat(), memory_id),
        )
        self.conn.commit()

    def prune_memories(self, older_than: datetime) -> int:
        """Delete memories older than the given datetime.

        Returns:
            Number of memories deleted.
        """
        cursor = self.conn.execute(
            "DELETE FROM memories WHERE created_at < ?",
            (older_than.isoformat(),),
        )
        self.conn.commit()

        # Rebuild FTS index after bulk delete
        try:
            self.conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
            self.conn.commit()
        except sqlite3.OperationalError:
            pass

        return cursor.rowcount

    def get_all_memories(self, limit: int = 1000) -> list[Memory]:
        """Retrieve all memories up to limit, ordered by creation date."""
        rows = self.conn.execute(
            "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    # ── Projects ──────────────────────────────────────────────────────

    def upsert_project(self, project: Project) -> None:
        """Insert or update a project record."""
        self.conn.execute(
            """
            INSERT INTO projects (path, name, last_indexed_at, memory_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                name = excluded.name,
                last_indexed_at = excluded.last_indexed_at,
                memory_count = excluded.memory_count
            """,
            (
                project.path,
                project.name,
                project.last_indexed_at.isoformat() if project.last_indexed_at else None,
                project.memory_count,
            ),
        )
        self.conn.commit()

    def list_projects(self) -> list[Project]:
        """List all indexed projects."""
        rows = self.conn.execute(
            "SELECT * FROM projects ORDER BY last_indexed_at DESC"
        ).fetchall()
        return [
            Project(
                path=r["path"],
                name=r["name"],
                last_indexed_at=_parse_dt(r["last_indexed_at"]),
                memory_count=r["memory_count"],
            )
            for r in rows
        ]

    def get_project(self, path: str) -> Project | None:
        """Retrieve a project by path."""
        row = self.conn.execute(
            "SELECT * FROM projects WHERE path = ?", (path,)
        ).fetchone()
        if row is None:
            return None
        return Project(
            path=row["path"],
            name=row["name"],
            last_indexed_at=_parse_dt(row["last_indexed_at"]),
            memory_count=row["memory_count"],
        )

    # ── Statistics ────────────────────────────────────────────────────

    def get_stats(self) -> MemoryStats:
        """Compute aggregate statistics about the memory database."""
        total_memories = self.conn.execute(
            "SELECT COUNT(*) FROM memories"
        ).fetchone()[0]

        total_sessions = self.conn.execute(
            "SELECT COUNT(*) FROM sessions"
        ).fetchone()[0]

        total_projects = self.conn.execute(
            "SELECT COUNT(*) FROM projects"
        ).fetchone()[0]

        # By category
        cat_rows = self.conn.execute(
            "SELECT category, COUNT(*) as cnt FROM memories GROUP BY category"
        ).fetchall()
        by_category = {r["category"]: r["cnt"] for r in cat_rows}

        # By project
        proj_rows = self.conn.execute(
            "SELECT project_path, COUNT(*) as cnt FROM memories GROUP BY project_path"
        ).fetchall()
        by_project = {r["project_path"]: r["cnt"] for r in proj_rows}

        # Date range
        oldest_row = self.conn.execute(
            "SELECT MIN(created_at) FROM memories"
        ).fetchone()
        newest_row = self.conn.execute(
            "SELECT MAX(created_at) FROM memories"
        ).fetchone()

        # Database file size
        db_size = 0
        try:
            db_size = os.path.getsize(self._db_path)
        except OSError:
            pass

        return MemoryStats(
            total_memories=total_memories,
            total_sessions=total_sessions,
            total_projects=total_projects,
            by_category=by_category,
            by_project=by_project,
            database_size_bytes=db_size,
            oldest_memory=_parse_dt(oldest_row[0]) if oldest_row and oldest_row[0] else None,
            newest_memory=_parse_dt(newest_row[0]) if newest_row and newest_row[0] else None,
        )

    # ── Private helpers ───────────────────────────────────────────────

    def _update_project_count(self, project_path: str) -> None:
        """Sync the memory_count on the projects table."""
        count = self.conn.execute(
            "SELECT COUNT(*) FROM memories WHERE project_path = ?",
            (project_path,),
        ).fetchone()[0]

        self.conn.execute(
            """
            INSERT INTO projects (path, name, last_indexed_at, memory_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                memory_count = excluded.memory_count,
                last_indexed_at = excluded.last_indexed_at
            """,
            (
                project_path,
                Path(project_path).name,
                datetime.utcnow().isoformat(),
                count,
            ),
        )
        self.conn.commit()

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> Session:
        return Session(
            id=row["id"],
            project_path=row["project_path"],
            started_at=_parse_dt(row["started_at"]),
            ended_at=_parse_dt(row["ended_at"]),
            indexed_at=_parse_dt(row["indexed_at"]),
            log_path=row["log_path"],
            summary=row["summary"],
        )

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            session_id=row["session_id"],
            project_path=row["project_path"],
            category=row["category"],
            content=row["content"],
            context=row["context"],
            importance=row["importance"],
            file_paths=row["file_paths"],
            embedding=row["embedding"],
            created_at=_parse_dt(row["created_at"]),
            accessed_at=_parse_dt(row["accessed_at"]),
            access_count=row["access_count"],
        )


def _parse_dt(value: str | None) -> datetime | None:
    """Parse an ISO datetime string, returning None for missing values."""
    if value is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
