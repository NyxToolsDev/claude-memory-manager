"""Local embeddings using sentence-transformers.

Provides an offline embedding provider using the all-MiniLM-L6-v2 model.
Requires the `sentence-transformers` package (install via pip install
claude-memory-manager[local]).

This module gracefully fails at import time if sentence-transformers
is not installed, allowing the rest of the application to function
without it.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_DIMENSION = 384


class LocalEmbeddingProvider:
    """Generate embeddings locally using sentence-transformers.

    The model is loaded lazily on first use and cached for subsequent calls.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._dimension = DEFAULT_DIMENSION

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        return self._dimension

    def _load_model(self) -> None:
        """Load the sentence-transformers model (lazy initialization)."""
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            # Update dimension from actual model
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(
                "Local model loaded (dimension=%d)", self._dimension
            )
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install it with: pip install claude-memory-manager[local]"
            )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts.

        Uses the sentence-transformers encode method, which handles
        batching internally.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors.
        """
        if not texts:
            return []

        self._load_model()
        assert self._model is not None

        # sentence-transformers .encode() returns numpy array
        embeddings = self._model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return [embedding.tolist() for embedding in embeddings]
