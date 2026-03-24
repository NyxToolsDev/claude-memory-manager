"""Index extracted memories into the SQLite database.

Handles the full pipeline from parsed sessions to stored memories:
1. Extract memories from session conversations
2. Generate embeddings for semantic search
3. Deduplicate against existing content
4. Store in SQLite with FTS5 indexing
5. Track session and project metadata
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path

from claude_memory.config import Config
from claude_memory.core.embedder import Embedder
from claude_memory.core.extractor import MemoryExtractor
from claude_memory.parsers.jsonl_parser import JsonlParser, ParsedSession
from claude_memory.storage.database import Database
from claude_memory.storage.models import Memory, Session

logger = logging.getLogger(__name__)


def _memory_content_hash(content: str) -> str:
    """Generate a deterministic hash for deduplication."""
    return hashlib.sha256(content.strip().lower().encode("utf-8")).hexdigest()


class IndexResult:
    """Result of an indexing operation."""

    def __init__(self) -> None:
        self.sessions_processed: int = 0
        self.sessions_skipped: int = 0
        self.memories_created: int = 0
        self.memories_deduplicated: int = 0
        self.errors: list[str] = []

    @property
    def total_sessions(self) -> int:
        return self.sessions_processed + self.sessions_skipped

    def __str__(self) -> str:
        return (
            f"Indexed {self.sessions_processed} sessions "
            f"({self.sessions_skipped} skipped), "
            f"{self.memories_created} memories created "
            f"({self.memories_deduplicated} duplicates skipped)"
        )


class Indexer:
    """Index memories from Claude Code session logs into the database.

    Coordinates parsing, extraction, embedding, and storage. Supports
    incremental indexing (only processes new sessions) and deduplication
    (skips memories with identical content hashes).
    """

    def __init__(
        self,
        db: Database,
        embedder: Embedder,
        config: Config,
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._config = config
        self._parser = JsonlParser()
        self._extractor = MemoryExtractor()
        self._existing_hashes: set[str] | None = None

    async def index_path(self, path: Path) -> IndexResult:
        """Index all session logs found under the given path.

        Discovers JSONL session files, skips already-indexed sessions,
        extracts memories, generates embeddings, and stores everything.

        Args:
            path: Directory to search for session logs.

        Returns:
            IndexResult with counts and any errors.
        """
        result = IndexResult()

        # Discover session files
        session_files = self._parser.discover_sessions(path)
        if not session_files:
            logger.info("No session files found under %s", path)
            return result

        logger.info("Found %d session files under %s", len(session_files), path)

        # Load existing content hashes for deduplication
        self._load_existing_hashes()

        for log_path in session_files:
            try:
                session_result = await self._index_session_file(log_path)
                if session_result == "skipped":
                    result.sessions_skipped += 1
                elif isinstance(session_result, tuple):
                    created, deduped = session_result
                    result.sessions_processed += 1
                    result.memories_created += created
                    result.memories_deduplicated += deduped
            except Exception as exc:
                error_msg = f"Error indexing {log_path}: {exc}"
                logger.error(error_msg)
                result.errors.append(error_msg)

        return result

    async def index_session(self, session: ParsedSession) -> tuple[int, int]:
        """Index a single already-parsed session.

        Args:
            session: A parsed session.

        Returns:
            Tuple of (memories_created, memories_deduplicated).
        """
        self._load_existing_hashes()

        # Record the session
        self._db.upsert_session(
            Session(
                id=session.session_id,
                project_path=session.project_path,
                started_at=session.started_at,
                ended_at=session.ended_at,
                indexed_at=datetime.utcnow(),
                log_path=session.log_path,
            )
        )

        # Extract memories
        memories = self._extractor.extract_from_session(session)
        if not memories:
            logger.debug("No memories extracted from session %s", session.session_id)
            return 0, 0

        # Deduplicate
        new_memories, deduped_count = self._deduplicate(memories)
        if not new_memories:
            return 0, deduped_count

        # Generate embeddings
        texts = [m.content for m in new_memories]
        embeddings = await self._embedder.embed_batch(texts)

        for memory, embedding in zip(new_memories, embeddings):
            memory.embedding = self._embedder.embed_to_bytes(embedding)

        # Store in database
        inserted = self._db.insert_memories_batch(new_memories)

        # Update existing hashes cache
        assert self._existing_hashes is not None
        for m in new_memories:
            self._existing_hashes.add(_memory_content_hash(m.content))

        logger.info(
            "Session %s: %d memories created, %d duplicates skipped",
            session.session_id,
            inserted,
            deduped_count,
        )

        return inserted, deduped_count

    async def _index_session_file(self, log_path: Path) -> str | tuple[int, int]:
        """Index a single JSONL session file.

        Returns:
            "skipped" if already indexed, or (created, deduped) counts.
        """
        session_id = log_path.stem

        # Skip already-indexed sessions
        if self._db.session_exists(session_id):
            logger.debug("Session %s already indexed, skipping", session_id)
            return "skipped"

        # Parse the session
        parsed = self._parser.parse_file(log_path)
        if parsed is None:
            logger.warning("Could not parse session file: %s", log_path)
            return "skipped"

        return await self.index_session(parsed)

    def _deduplicate(self, memories: list[Memory]) -> tuple[list[Memory], int]:
        """Remove memories whose content hash already exists.

        Returns:
            Tuple of (unique_memories, deduplicated_count).
        """
        assert self._existing_hashes is not None
        unique: list[Memory] = []
        dupes = 0

        for memory in memories:
            h = _memory_content_hash(memory.content)
            if h in self._existing_hashes:
                dupes += 1
            else:
                unique.append(memory)

        return unique, dupes

    def _load_existing_hashes(self) -> None:
        """Load content hashes of all existing memories for deduplication."""
        if self._existing_hashes is not None:
            return

        self._existing_hashes = set()
        existing = self._db.get_all_memories(limit=100_000)
        for memory in existing:
            self._existing_hashes.add(_memory_content_hash(memory.content))

        logger.debug("Loaded %d existing content hashes", len(self._existing_hashes))
