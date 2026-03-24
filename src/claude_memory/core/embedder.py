"""Generate and manage embeddings for memory content.

Supports multiple embedding providers:
- Anthropic/Voyage API (remote, high quality)
- sentence-transformers (local, no API key needed)
- Stub fallback (returns zero vectors when no provider is available)

Embeddings are serialized to bytes for efficient SQLite BLOB storage.
"""

from __future__ import annotations

import hashlib
import logging
import struct
from typing import Protocol

import numpy as np

from claude_memory.config import Config

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers."""

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        ...

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        ...


def serialize_embedding(embedding: list[float] | np.ndarray) -> bytes:
    """Serialize an embedding vector to bytes for SQLite BLOB storage.

    Uses little-endian float32 packing for compact storage.

    Args:
        embedding: A list of floats or numpy array.

    Returns:
        Packed bytes representation.
    """
    if isinstance(embedding, np.ndarray):
        return embedding.astype(np.float32).tobytes()
    return struct.pack(f"<{len(embedding)}f", *embedding)


def deserialize_embedding(data: bytes) -> np.ndarray:
    """Deserialize bytes back to a numpy float32 array.

    Args:
        data: Packed bytes from serialize_embedding.

    Returns:
        Numpy float32 array.
    """
    count = len(data) // 4  # float32 = 4 bytes
    values = struct.unpack(f"<{count}f", data)
    return np.array(values, dtype=np.float32)


def content_hash(text: str) -> str:
    """Generate a SHA-256 hash of text content for cache keys."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Embedder:
    """Manages embedding generation with caching and provider selection.

    Selects the appropriate embedding provider based on configuration,
    batches requests for efficiency, and caches results to avoid
    recomputation.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._cache: dict[str, list[float]] = {}
        self._provider: EmbeddingProvider | None = None

    @property
    def dimension(self) -> int:
        """Return the configured embedding dimension."""
        return self._config.embedding_dimension

    async def initialize(self) -> None:
        """Initialize the embedding provider based on configuration.

        Attempts providers in order:
        1. Voyage API (if API key provided)
        2. Anthropic API (if API key provided)
        3. Local sentence-transformers (if installed)
        4. Stub provider (zero vectors)
        """
        provider_type = self._config.embedding_provider

        if provider_type == "voyage" and self._config.voyage_api_key:
            from claude_memory.integrations.anthropic_embeddings import VoyageEmbeddingProvider

            self._provider = VoyageEmbeddingProvider(
                api_key=self._config.voyage_api_key,
            )
            logger.info("Using Voyage AI embeddings (dimension=%d)", self._provider.dimension)
            return

        if provider_type == "anthropic" and self._config.anthropic_api_key:
            from claude_memory.integrations.anthropic_embeddings import VoyageEmbeddingProvider

            self._provider = VoyageEmbeddingProvider(
                api_key=self._config.anthropic_api_key,
            )
            logger.info("Using Anthropic/Voyage embeddings (dimension=%d)", self._provider.dimension)
            return

        if provider_type == "local":
            try:
                from claude_memory.integrations.local_embeddings import (
                    LocalEmbeddingProvider,
                )

                self._provider = LocalEmbeddingProvider()
                logger.info(
                    "Using local sentence-transformers (dimension=%d)",
                    self._provider.dimension,
                )
                return
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed; "
                    "install with: pip install claude-memory-manager[local]"
                )

        # Fallback: stub provider
        self._provider = _StubProvider(self._config.embedding_dimension)
        logger.warning(
            "Using stub embeddings (zero vectors). "
            "Semantic search will not work. Configure an API key or install "
            "sentence-transformers for real embeddings."
        )

    async def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.
        """
        key = content_hash(text)
        if key in self._cache:
            return self._cache[key]

        results = await self.embed_batch([text])
        return results[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts.

        Uses caching to skip already-computed embeddings.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors in the same order as input.
        """
        if self._provider is None:
            await self.initialize()
        assert self._provider is not None

        # Separate cached vs. uncached
        results: list[list[float] | None] = [None] * len(texts)
        to_compute: list[tuple[int, str]] = []

        for i, text in enumerate(texts):
            key = content_hash(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                to_compute.append((i, text))

        if to_compute:
            uncached_texts = [t for _, t in to_compute]
            try:
                embeddings = await self._provider.embed_texts(uncached_texts)
            except Exception:
                logger.exception("Embedding generation failed for batch of %d texts", len(uncached_texts))
                # Return zero vectors on failure
                dim = self._provider.dimension
                embeddings = [[0.0] * dim for _ in uncached_texts]

            for (idx, text), embedding in zip(to_compute, embeddings):
                key = content_hash(text)
                self._cache[key] = embedding
                results[idx] = embedding

        return [r if r is not None else [0.0] * self.dimension for r in results]

    def embed_to_bytes(self, embedding: list[float]) -> bytes:
        """Serialize an embedding for database storage."""
        return serialize_embedding(embedding)

    def clear_cache(self) -> None:
        """Clear the in-memory embedding cache."""
        self._cache.clear()


class _StubProvider:
    """Fallback provider that returns zero vectors."""

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self._dimension for _ in texts]
