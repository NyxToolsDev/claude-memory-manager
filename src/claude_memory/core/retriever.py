"""Retrieve relevant memories using hybrid semantic + keyword search.

Combines cosine-similarity vector search with SQLite FTS5 keyword search,
using a weighted hybrid score to produce the best results.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np

from claude_memory.core.embedder import Embedder, deserialize_embedding
from claude_memory.storage.database import Database
from claude_memory.storage.models import Memory, SearchResult

logger = logging.getLogger(__name__)

# Hybrid ranking weights
SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Returns 0.0 if either vector has zero magnitude.
    """
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class Retriever:
    """Retrieve relevant memories with hybrid semantic + keyword ranking.

    Search flow:
    1. Generate query embedding via Embedder
    2. Perform semantic search (cosine similarity on stored embeddings)
    3. Perform FTS5 keyword search
    4. Combine scores: 0.7 * semantic + 0.3 * keyword
    5. Apply optional filters (project, category, date range)
    6. Return top-K results, updating access tracking
    """

    def __init__(self, db: Database, embedder: Embedder) -> None:
        self._db = db
        self._embedder = embedder

    async def search(
        self,
        query: str,
        project_path: str | None = None,
        category: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 5,
        semantic_weight: float = SEMANTIC_WEIGHT,
        keyword_weight: float = KEYWORD_WEIGHT,
    ) -> list[SearchResult]:
        """Perform a hybrid search across all memories.

        Args:
            query: The search query string.
            project_path: Optional project path filter.
            category: Optional category filter.
            date_from: Optional start date filter.
            date_to: Optional end date filter.
            limit: Maximum number of results to return.
            semantic_weight: Weight for semantic similarity score (0-1).
            keyword_weight: Weight for keyword match score (0-1).

        Returns:
            List of SearchResult objects ordered by relevance, highest first.
        """
        # Run both search strategies
        semantic_results = await self._semantic_search(
            query, project_path=project_path, category=category, limit=limit * 3
        )
        keyword_results = self._keyword_search(
            query, project_path=project_path, category=category, limit=limit * 3
        )

        # Merge and rank
        combined = self._hybrid_rank(
            semantic_results,
            keyword_results,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

        # Apply date filters
        if date_from or date_to:
            combined = self._filter_by_date(combined, date_from, date_to)

        # Take top-K
        top_results = combined[:limit]

        # Record access for retrieved memories
        for result in top_results:
            try:
                self._db.record_access(result.memory.id)
            except Exception:
                logger.debug("Could not record access for memory %s", result.memory.id)

        return top_results

    async def _semantic_search(
        self,
        query: str,
        project_path: str | None = None,
        category: str | None = None,
        limit: int = 15,
    ) -> list[SearchResult]:
        """Perform cosine-similarity search on embeddings."""
        # Get query embedding
        query_embedding = await self._embedder.embed_text(query)
        query_vec = np.array(query_embedding, dtype=np.float32)

        # Check if query vector is all zeros (stub provider)
        if np.linalg.norm(query_vec) == 0.0:
            return []

        # Retrieve candidate memories with embeddings
        candidates = self._db.get_memories_with_embeddings(
            project_path=project_path,
            category=category,
            limit=limit * 5,  # Over-fetch for better ranking
        )

        results: list[SearchResult] = []
        for memory in candidates:
            if memory.embedding is None:
                continue
            try:
                stored_vec = deserialize_embedding(memory.embedding)
                score = _cosine_similarity(query_vec, stored_vec)
                if score > 0.0:
                    results.append(
                        SearchResult(
                            memory=memory,
                            score=max(0.0, min(1.0, score)),
                            match_type="semantic",
                        )
                    )
            except Exception:
                logger.debug("Failed to compute similarity for memory %s", memory.id)
                continue

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]

    def _keyword_search(
        self,
        query: str,
        project_path: str | None = None,
        category: str | None = None,
        limit: int = 15,
    ) -> list[SearchResult]:
        """Perform FTS5 keyword search."""
        try:
            memories = self._db.search_fts(
                query=query,
                project_path=project_path,
                category=category,
                limit=limit,
            )
        except Exception:
            logger.debug("FTS search failed for query: %s", query)
            return []

        results: list[SearchResult] = []
        for i, memory in enumerate(memories):
            # FTS results are ranked by SQLite; normalize to 0-1
            score = max(0.0, 1.0 - (i * 0.1))
            results.append(
                SearchResult(
                    memory=memory,
                    score=score,
                    match_type="keyword",
                )
            )

        return results

    def _hybrid_rank(
        self,
        semantic_results: list[SearchResult],
        keyword_results: list[SearchResult],
        semantic_weight: float,
        keyword_weight: float,
    ) -> list[SearchResult]:
        """Combine semantic and keyword results with weighted scoring.

        Memories appearing in both result sets get a combined score.
        Memories in only one set use that score alone (weighted).
        """
        scores: dict[str, float] = {}
        memory_map: dict[str, Memory] = {}

        for result in semantic_results:
            mid = result.memory.id
            scores[mid] = scores.get(mid, 0.0) + result.score * semantic_weight
            memory_map[mid] = result.memory

        for result in keyword_results:
            mid = result.memory.id
            scores[mid] = scores.get(mid, 0.0) + result.score * keyword_weight
            memory_map[mid] = result.memory

        # Build final results
        combined: list[SearchResult] = []
        for mid, score in scores.items():
            # Determine match type
            in_semantic = any(r.memory.id == mid for r in semantic_results)
            in_keyword = any(r.memory.id == mid for r in keyword_results)

            if in_semantic and in_keyword:
                match_type = "hybrid"
            elif in_semantic:
                match_type = "semantic"
            else:
                match_type = "keyword"

            combined.append(
                SearchResult(
                    memory=memory_map[mid],
                    score=min(score, 1.0),
                    match_type=match_type,
                )
            )

        combined.sort(key=lambda r: r.score, reverse=True)
        return combined

    @staticmethod
    def _filter_by_date(
        results: list[SearchResult],
        date_from: datetime | None,
        date_to: datetime | None,
    ) -> list[SearchResult]:
        """Filter results by date range."""
        filtered: list[SearchResult] = []
        for result in results:
            created = result.memory.created_at
            if created is None:
                filtered.append(result)
                continue
            if date_from and created < date_from:
                continue
            if date_to and created > date_to:
                continue
            filtered.append(result)
        return filtered
