"""Voyage AI / Anthropic embeddings via HTTP API.

Calls the Voyage AI embeddings endpoint (also usable with Anthropic keys)
to generate high-quality text embeddings. Handles errors, retries, and
rate limiting.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

logger = logging.getLogger(__name__)

VOYAGE_API_URL = "https://api.voyageai.com/v1/embeddings"
DEFAULT_MODEL = "voyage-code-2"
DEFAULT_DIMENSION = 1024
MAX_BATCH_SIZE = 128
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 1.0


class VoyageEmbeddingProvider:
    """Generate embeddings via the Voyage AI API.

    Supports batched requests with automatic retry and exponential backoff
    for rate-limit and transient errors.
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        api_url: str = VOYAGE_API_URL,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._api_url = api_url
        self._dimension = DEFAULT_DIMENSION

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts.

        Automatically batches large requests. Retries on transient errors
        with exponential backoff.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors in the same order as input.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        # Process in batches
        for i in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[i : i + MAX_BATCH_SIZE]
            batch_embeddings = await self._embed_batch(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Send a single batch of texts to the API with retry logic."""
        backoff = INITIAL_BACKOFF_SECONDS

        for attempt in range(MAX_RETRIES):
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(
                        self._api_url,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": self._model,
                            "input": texts,
                            "input_type": "document",
                        },
                    )

                if response.status_code == 200:
                    data = response.json()
                    embeddings = [item["embedding"] for item in data["data"]]
                    # Update dimension from actual response
                    if embeddings and len(embeddings[0]) != self._dimension:
                        self._dimension = len(embeddings[0])
                    return embeddings

                if response.status_code == 429:
                    # Rate limited — back off
                    retry_after = response.headers.get("retry-after")
                    wait = float(retry_after) if retry_after else backoff
                    logger.warning(
                        "Rate limited by Voyage API, waiting %.1fs (attempt %d/%d)",
                        wait,
                        attempt + 1,
                        MAX_RETRIES,
                    )
                    await asyncio.sleep(wait)
                    backoff *= 2
                    continue

                if response.status_code >= 500:
                    # Server error — retry
                    logger.warning(
                        "Voyage API server error %d, retrying in %.1fs (attempt %d/%d)",
                        response.status_code,
                        backoff,
                        attempt + 1,
                        MAX_RETRIES,
                    )
                    await asyncio.sleep(backoff)
                    backoff *= 2
                    continue

                # Client error — don't retry
                error_body = response.text[:500]
                raise RuntimeError(
                    f"Voyage API error {response.status_code}: {error_body}"
                )

            except httpx.TimeoutException:
                logger.warning(
                    "Voyage API timeout, retrying in %.1fs (attempt %d/%d)",
                    backoff,
                    attempt + 1,
                    MAX_RETRIES,
                )
                await asyncio.sleep(backoff)
                backoff *= 2
            except httpx.HTTPError as exc:
                logger.warning(
                    "Voyage API HTTP error: %s, retrying in %.1fs (attempt %d/%d)",
                    exc,
                    backoff,
                    attempt + 1,
                    MAX_RETRIES,
                )
                await asyncio.sleep(backoff)
                backoff *= 2

        raise RuntimeError(
            f"Voyage API embedding request failed after {MAX_RETRIES} retries"
        )
