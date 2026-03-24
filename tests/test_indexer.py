"""Tests for the memory indexer."""

from __future__ import annotations

from pathlib import Path

import pytest

from claude_memory.config import Config
from claude_memory.core.embedder import Embedder
from claude_memory.core.indexer import Indexer, IndexResult
from claude_memory.parsers.jsonl_parser import ParsedSession
from claude_memory.storage.database import Database


class TestIndexer:
    """Test the Indexer class."""

    @pytest.fixture()
    def indexer(self, db: Database, embedder: Embedder, config: Config) -> Indexer:
        return Indexer(db, embedder, config)

    @pytest.mark.asyncio
    async def test_index_session(
        self, indexer: Indexer, sample_session: ParsedSession, db: Database
    ) -> None:
        """Indexing a session stores memories in the database."""
        await indexer._embedder.initialize()
        created, deduped = await indexer.index_session(sample_session)

        assert created > 0
        assert deduped == 0

        # Verify session was recorded
        session = db.get_session(sample_session.session_id)
        assert session is not None
        assert session.project_path == sample_session.project_path

    @pytest.mark.asyncio
    async def test_incremental_indexing(
        self, indexer: Indexer, sample_session: ParsedSession, db: Database
    ) -> None:
        """Indexing the same session twice does not create duplicate memories."""
        await indexer._embedder.initialize()

        created1, _ = await indexer.index_session(sample_session)
        assert created1 > 0

        # Reset the hash cache to simulate a fresh run
        indexer._existing_hashes = None

        created2, deduped2 = await indexer.index_session(sample_session)
        assert created2 == 0
        assert deduped2 >= created1

    @pytest.mark.asyncio
    async def test_index_path(
        self,
        indexer: Indexer,
        sample_jsonl_file: Path,
        db: Database,
    ) -> None:
        """Indexing a directory discovers and processes session files."""
        await indexer._embedder.initialize()

        # The sample_jsonl_file is at sessions/abc123/sessions/test-session-001.jsonl
        base_path = sample_jsonl_file.parent.parent.parent
        result = await indexer.index_path(base_path)

        assert isinstance(result, IndexResult)
        assert result.sessions_processed >= 1
        assert result.memories_created >= 0

    @pytest.mark.asyncio
    async def test_index_empty_directory(
        self, indexer: Indexer, tmp_dir: Path
    ) -> None:
        """Indexing an empty directory returns zero results."""
        await indexer._embedder.initialize()
        empty_dir = tmp_dir / "empty"
        empty_dir.mkdir()

        result = await indexer.index_path(empty_dir)

        assert result.sessions_processed == 0
        assert result.memories_created == 0

    @pytest.mark.asyncio
    async def test_index_result_str(self) -> None:
        """IndexResult __str__ is human-readable."""
        result = IndexResult()
        result.sessions_processed = 5
        result.sessions_skipped = 2
        result.memories_created = 15
        result.memories_deduplicated = 3

        text = str(result)
        assert "5 sessions" in text
        assert "15 memories" in text

    @pytest.mark.asyncio
    async def test_deduplication_by_content_hash(
        self, indexer: Indexer, sample_session: ParsedSession, db: Database
    ) -> None:
        """Memories with identical content hashes are not inserted twice."""
        await indexer._embedder.initialize()

        # Index once
        created1, _ = await indexer.index_session(sample_session)

        # Get total memories in DB
        stats1 = db.get_stats()

        # Index again (hashes should already exist)
        indexer._existing_hashes = None
        created2, deduped2 = await indexer.index_session(sample_session)

        stats2 = db.get_stats()

        # No new memories should have been added
        assert created2 == 0
        assert stats1.total_memories == stats2.total_memories
