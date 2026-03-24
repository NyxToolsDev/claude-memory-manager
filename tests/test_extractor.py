"""Tests for the memory extractor."""

from __future__ import annotations

from datetime import datetime

import pytest

from claude_memory.core.extractor import MemoryExtractor
from claude_memory.parsers.jsonl_parser import ParsedMessage, ParsedSession


class TestMemoryExtractor:
    """Test the MemoryExtractor class."""

    def setup_method(self) -> None:
        self.extractor = MemoryExtractor()

    def test_extract_decision(self, sample_session: ParsedSession) -> None:
        """Extracting from a session identifies architectural decisions."""
        memories = self.extractor.extract_from_session(sample_session)

        decision_memories = [m for m in memories if m.category == "decision"]
        assert len(decision_memories) >= 1

        # Should capture the passport.js decision
        contents = " ".join(m.content for m in decision_memories)
        assert "passport" in contents.lower() or "jwt" in contents.lower()

    def test_extract_bug_fix(self, sample_session: ParsedSession) -> None:
        """Extracting from a session identifies bug fixes."""
        memories = self.extractor.extract_from_session(sample_session)

        bug_memories = [m for m in memories if m.category == "bug_fix"]
        assert len(bug_memories) >= 1

        # Should capture the bcrypt bug
        contents = " ".join(m.content for m in bug_memories)
        assert "bcrypt" in contents.lower() or "bug" in contents.lower()

    def test_extract_sets_project_path(self, sample_session: ParsedSession) -> None:
        """Extracted memories have the correct project path."""
        memories = self.extractor.extract_from_session(sample_session)
        assert len(memories) > 0

        for memory in memories:
            assert memory.project_path == sample_session.project_path

    def test_extract_sets_session_id(self, sample_session: ParsedSession) -> None:
        """Extracted memories reference the source session."""
        memories = self.extractor.extract_from_session(sample_session)
        assert len(memories) > 0

        for memory in memories:
            assert memory.session_id == sample_session.session_id

    def test_importance_scoring(self, sample_session: ParsedSession) -> None:
        """Extracted memories have importance scores between 0 and 1."""
        memories = self.extractor.extract_from_session(sample_session)
        assert len(memories) > 0

        for memory in memories:
            assert 0.0 <= memory.importance <= 1.0

    def test_file_paths_captured(self, sample_session: ParsedSession) -> None:
        """Memories from messages with file operations include file paths."""
        memories = self.extractor.extract_from_session(sample_session)

        # At least one memory should have file paths
        memories_with_files = [m for m in memories if m.file_paths]
        assert len(memories_with_files) >= 1

    def test_deduplication_within_session(self) -> None:
        """Identical content in the same session is not duplicated."""
        repeated_content = (
            "I'll use Redis because it provides fast in-memory caching "
            "with persistence options."
        )
        session = ParsedSession(
            session_id="dedup-test",
            project_path="/test/project",
            messages=[
                ParsedMessage(role="human", content="Set up caching"),
                ParsedMessage(role="assistant", content=repeated_content),
                ParsedMessage(role="human", content="Can you explain that again?"),
                ParsedMessage(role="assistant", content=repeated_content),
            ],
        )

        memories = self.extractor.extract_from_session(session)
        contents = [m.content for m in memories]

        # Should not have exact duplicates
        assert len(contents) == len(set(contents))

    def test_empty_session_returns_empty(self) -> None:
        """An empty session produces no memories."""
        session = ParsedSession(
            session_id="empty",
            project_path="/test",
            messages=[],
        )
        memories = self.extractor.extract_from_session(session)
        assert memories == []

    def test_short_messages_filtered(self) -> None:
        """Very short messages are not extracted as memories."""
        session = ParsedSession(
            session_id="short-test",
            project_path="/test",
            messages=[
                ParsedMessage(role="human", content="ok"),
                ParsedMessage(role="assistant", content="Done."),
            ],
        )
        memories = self.extractor.extract_from_session(session)
        # Should produce at most a discussion summary, not pattern matches
        for m in memories:
            assert m.category == "discussion" or len(m.content) >= 20

    def test_min_importance_filter(self) -> None:
        """Extractor respects min_importance threshold."""
        extractor = MemoryExtractor(min_importance=0.9)
        session = ParsedSession(
            session_id="high-bar",
            project_path="/test",
            messages=[
                ParsedMessage(role="human", content="What color should the button be?"),
                ParsedMessage(
                    role="assistant",
                    content="I configured the button color to blue in the settings.",
                ),
            ],
        )
        memories = extractor.extract_from_session(session)
        for m in memories:
            assert m.importance >= 0.9 or m.category == "discussion"

    def test_all_valid_categories(self, sample_session: ParsedSession) -> None:
        """All extracted memories have valid categories."""
        from claude_memory.storage.models import VALID_CATEGORIES

        memories = self.extractor.extract_from_session(sample_session)
        for memory in memories:
            assert memory.category in VALID_CATEGORIES
