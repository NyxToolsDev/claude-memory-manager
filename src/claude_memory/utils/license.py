"""Lemon Squeezy license validation with 24-hour caching.

Validates license keys against the Lemon Squeezy API and caches
the result locally to avoid excessive API calls. Degrades gracefully
when the API is unreachable — previously valid licenses remain valid
for the cache duration.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

LEMONSQUEEZY_VALIDATE_URL = "https://api.lemonsqueezy.com/v1/licenses/validate"
CACHE_DURATION_SECONDS = 86_400  # 24 hours
CACHE_FILE_NAME = ".license_cache.json"


class LicenseStatus:
    """Represents the result of a license validation check."""

    def __init__(
        self,
        valid: bool,
        license_key: str = "",
        customer_name: str = "",
        product_name: str = "",
        error: str = "",
    ) -> None:
        self.valid = valid
        self.license_key = license_key
        self.customer_name = customer_name
        self.product_name = product_name
        self.error = error

    def __bool__(self) -> bool:
        return self.valid


def _cache_path(cache_dir: Path) -> Path:
    """Return the path to the license cache file."""
    return cache_dir / CACHE_FILE_NAME


def _read_cache(cache_dir: Path) -> LicenseStatus | None:
    """Read a cached license validation result if still valid."""
    path = _cache_path(cache_dir)
    if not path.exists():
        return None

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        cached_at = data.get("cached_at", 0)
        if time.time() - cached_at > CACHE_DURATION_SECONDS:
            logger.debug("License cache expired")
            return None

        return LicenseStatus(
            valid=data.get("valid", False),
            license_key=data.get("license_key", ""),
            customer_name=data.get("customer_name", ""),
            product_name=data.get("product_name", ""),
        )
    except (json.JSONDecodeError, OSError):
        return None


def _write_cache(cache_dir: Path, status: LicenseStatus) -> None:
    """Write a license validation result to the cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir)

    data = {
        "valid": status.valid,
        "license_key": status.license_key,
        "customer_name": status.customer_name,
        "product_name": status.product_name,
        "cached_at": time.time(),
    }

    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError as exc:
        logger.warning("Could not write license cache: %s", exc)


async def validate_license(
    license_key: str,
    cache_dir: Path,
) -> LicenseStatus:
    """Validate a Lemon Squeezy license key.

    Checks the local cache first. If the cache is expired or missing,
    calls the Lemon Squeezy API. On API failure, returns the cached
    result if available (graceful degradation).

    Args:
        license_key: The license key to validate.
        cache_dir: Directory to store the cache file.

    Returns:
        A LicenseStatus indicating validity.
    """
    if not license_key:
        return LicenseStatus(valid=False, error="No license key provided")

    # Check cache first
    cached = _read_cache(cache_dir)
    if cached is not None and cached.license_key == license_key:
        logger.debug("Using cached license status: valid=%s", cached.valid)
        return cached

    # Call API
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                LEMONSQUEEZY_VALIDATE_URL,
                json={"license_key": license_key},
                headers={"Accept": "application/json"},
            )

        if response.status_code == 200:
            data = response.json()
            valid = data.get("valid", False)
            meta = data.get("meta", {})

            status = LicenseStatus(
                valid=valid,
                license_key=license_key,
                customer_name=meta.get("customer_name", ""),
                product_name=meta.get("product_name", ""),
            )
            _write_cache(cache_dir, status)
            return status

        # Non-200 response
        status = LicenseStatus(
            valid=False,
            license_key=license_key,
            error=f"API returned status {response.status_code}",
        )
        _write_cache(cache_dir, status)
        return status

    except (httpx.HTTPError, httpx.TimeoutException) as exc:
        logger.warning("License validation API unreachable: %s", exc)

        # Graceful degradation: use expired cache if available
        expired_cached = _read_cache.__wrapped__(cache_dir) if hasattr(_read_cache, '__wrapped__') else None
        if expired_cached is None:
            # Try reading the file directly without expiry check
            path = _cache_path(cache_dir)
            if path.exists():
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                    return LicenseStatus(
                        valid=data.get("valid", False),
                        license_key=data.get("license_key", ""),
                        customer_name=data.get("customer_name", ""),
                        product_name=data.get("product_name", ""),
                        error="Cached (API unreachable)",
                    )
                except (json.JSONDecodeError, OSError):
                    pass

        return LicenseStatus(
            valid=False,
            license_key=license_key,
            error=f"API unreachable: {exc}",
        )
