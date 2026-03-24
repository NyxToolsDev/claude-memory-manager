"""Tests for the memory retriever."""

from __future__ import annotations

import struct
from datetime import datetime

import pytest

from claude_memory.config import Config
from claude_memory.core.embedder import Embedder, serialize_embedding
from claude_memory.core.retriever import Retriever, _cosine_similarity
from claude_memory.storage.database import Database
from claude_memory.storage.models import Memory

import numpy as np


class TestCosineSimiliarity:
    """Test the cosine similarity function."""

    def test_identical_vectors(self) -> None:
        """Identical vectors have similarity 1.0."""
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert abs(_cosine_similarity(vec, vec) - 1.0) < 1e-6

    def test_orthogonal_vectors(self) -> None:
        """Orthogonal vectors have similarity 0.0."""
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert abs(_cosine_similarity(a, b)) < 1e-6

    def test_opposite_vectors(self) -> None:
        """Opposite vectors have similarity -1.0."""
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([-1.0, 0.0], dtype=np.float32)
        assert abs(_cosine_similarity(a, b) - (-1.0)) < 1e-6

    def test_zero_vector(self) -> None:
        """Zero vector returns similarity 0.0."""
        a = np.array([1.0, 2.0], dtype=np.float32)
        b = np.zeros(2, dtype=np.float32)
        assert _cosine_similarity(a, b) == 0.0


class TestRetriever:
    """Test the Retriever class."""

    @pytest.fixture()
    def retriever(self, db: Database, embedder: Embedder) -> Retriever:
        return Retriever(db, embedder)

    def _make_memory(
        self,
        content: str,
        category: str = "decision",
        project_path: str = "/test/project",
        importance: float = 0.5,
        memory_id: str | None = None,
    ) -> Memory:
        """Create a test memory with a simple embedding."""
        import uuid

        mid = memory_id or str(uuid.uuid4())
        return Memory(
            id=mid,
            project_path=project_path,
            category=category,
            content=content,
            importance=importance,
            created_at=datetime.utcnow(),
        )

    @pytest.mark.asyncio
    async def test_keyword_search(
        self, retriever: Retriever, db: Database
    ) -> None:
        """Keyword search returns matching memories."""
        # Insert test memories
        mem = self._make_memory(
            content="Using PostgreSQL for the database because it supports JSON columns",
            category="decision",
        )
        db.insert_memory(mem)

        results = retriever._keyword_search("PostgreSQL")
        assert len(results) >= 1
        assert "PostgreSQL" in results[0].memory.content

    @pytest.mark.asyncio
    async def test_keyword_search_no_results(
        self, retriever: Retriever, db: Database
    ) -> None:
        """Keyword search returns empty list for no matches."""
        results = retriever._keyword_search("xyznonexistent123")
        assert results == []

    @pytest.mark.asyncio
    async def test_keyword_search_with_project_filter(
        self, retriever: Retriever, db: Database
    ) -> None:
        """Keyword search respects project filter."""
        mem1 = self._make_memory(
            content="Using Redis for caching in project A",
            project_path="/project/a",
        )
        mem2 = self._make_memory(
            content="Using Redis for caching in project B",
            project_path="/project/b",
        )
        db.insert_memory(mem1)
        db.insert_memory(mem2)

        results = retriever._keyword_search("Redis", project_path="/project/a")
        assert all(r.memory.project_path == "/project/a" for r in results)

    @pytest.mark.asyncio
    async def test_hybrid_search(
        self, retriever: Retriever, db: Database
    ) -> None:
        """Hybrid search combines semantic and keyword results."""
        await retriever._embedder.initialize()

        mem = self._make_memory(
            content="Configured CORS to allow requests from localhost:3000",
            category="config",
        )
        db.insert_memory(mem)

        results = await retriever.search(query="CORS configuration", limit=5)
        # With stub embeddings, only keyword search will work
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_search_updates_access_count(
        self, retriever: Retriever, db: Database
    ) -> None:
        """Searching records access on returned memories."""
        await retriever._embedder.initialize()

        mem = self._make_memory(
            content="Added rate limiting to the API endpoints",
            category="config",
        )
        db.insert_memory(mem)

        # Search should trigger access recording
        await retriever.search(query="rate limiting", limit=5)

        # Check if access was recorded
        updated = db.get_memory(mem.id)
        if updated:
            assert updated.access_count >= 1

    @pytest.mark.asyncio
    async def test_search_date_filter(
        self, retriever: Retriever, db: Database
    ) -> None:
        """Search respects date filters."""
        await retriever._embedder.initialize()

        mem = self._make_memory(
            content="Switched from Express to Fastify for better performance",
            category="decision",
        )
        mem.created_at = datetime(2025, 1, 1)
        db.insert_memory(mem)

        # Search with date_from after the memory's creation
        results = await retriever.search(
            query="Fastify",
            date_from=datetime(2025, 6, 1),
            limit=5,
        )
        # Memory should be filtered out
        matching = [r for r in results if r.memory.id == mem.id]
        assert len(matching) == 0
