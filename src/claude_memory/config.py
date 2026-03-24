"""Configuration management for Claude Memory Manager.

Loads configuration from environment variables and a TOML/JSON config file,
with sensible defaults for all settings.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


DEFAULT_SESSIONS_PATH = Path.home() / ".claude" / "projects"
DEFAULT_DATABASE_DIR = Path.home() / ".claude-memory"
DEFAULT_DATABASE_PATH = DEFAULT_DATABASE_DIR / "memory.db"
DEFAULT_CONFIG_PATH = DEFAULT_DATABASE_DIR / "config.json"

EmbeddingProvider = Literal["anthropic", "voyage", "local"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Config(BaseModel):
    """Application configuration with environment variable overrides."""

    claude_sessions_path: Path = Field(
        default=DEFAULT_SESSIONS_PATH,
        description="Path to Claude Code session logs directory",
    )
    database_path: Path = Field(
        default=DEFAULT_DATABASE_PATH,
        description="Path to SQLite memory database",
    )
    embedding_provider: EmbeddingProvider = Field(
        default="local",
        description="Embedding provider: anthropic, voyage, or local",
    )
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key for embeddings",
    )
    voyage_api_key: str = Field(
        default="",
        description="Voyage AI API key for embeddings",
    )
    license_key: str = Field(
        default="",
        description="Lemon Squeezy license key",
    )
    max_context_tokens: int = Field(
        default=2000,
        description="Maximum tokens for context summaries",
    )
    auto_ingest: bool = Field(
        default=False,
        description="Automatically ingest new sessions on startup",
    )
    log_level: LogLevel = Field(
        default="INFO",
        description="Logging level",
    )
    embedding_dimension: int = Field(
        default=384,
        description="Embedding vector dimension (384 for MiniLM, 1024 for Voyage)",
    )
    watch_interval_seconds: int = Field(
        default=30,
        description="Interval in seconds for watch mode polling",
    )
    max_results: int = Field(
        default=10,
        description="Default max results for search queries",
    )

    @classmethod
    def load(cls, config_path: Path | None = None) -> Config:
        """Load configuration from file and environment variables.

        Environment variables take precedence over file values.
        File values take precedence over defaults.
        """
        file_values: dict[str, object] = {}
        path = config_path or DEFAULT_CONFIG_PATH

        if path.exists():
            with open(path, encoding="utf-8") as f:
                file_values = json.load(f)

        # Environment variable overrides
        env_mapping: dict[str, str] = {
            "CLAUDE_SESSIONS_PATH": "claude_sessions_path",
            "CLAUDE_MEMORY_DB_PATH": "database_path",
            "CLAUDE_MEMORY_EMBEDDING_PROVIDER": "embedding_provider",
            "ANTHROPIC_API_KEY": "anthropic_api_key",
            "VOYAGE_API_KEY": "voyage_api_key",
            "CLAUDE_MEMORY_LICENSE_KEY": "license_key",
            "CLAUDE_MEMORY_MAX_TOKENS": "max_context_tokens",
            "CLAUDE_MEMORY_AUTO_INGEST": "auto_ingest",
            "CLAUDE_MEMORY_LOG_LEVEL": "log_level",
        }

        for env_var, config_key in env_mapping.items():
            env_value = os.environ.get(env_var)
            if env_value is not None:
                if config_key == "auto_ingest":
                    file_values[config_key] = env_value.lower() in ("true", "1", "yes")
                elif config_key == "max_context_tokens":
                    file_values[config_key] = int(env_value)
                else:
                    file_values[config_key] = env_value

        return cls(**file_values)

    def save(self, config_path: Path | None = None) -> None:
        """Persist current configuration to file."""
        path = config_path or DEFAULT_CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.model_dump(mode="json")
        # Convert Path objects to strings for JSON serialization
        for key in ("claude_sessions_path", "database_path"):
            data[key] = str(data[key])

        # Never persist secrets to disk
        data.pop("anthropic_api_key", None)
        data.pop("voyage_api_key", None)
        data.pop("license_key", None)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
