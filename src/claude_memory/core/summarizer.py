"""Generate context summaries for projects.

Retrieves all memories for a project, groups them by category,
prioritizes by importance and recency, and generates a markdown
summary that fits within a configurable token budget.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime

from claude_memory.config import Config
from claude_memory.storage.database import Database
from claude_memory.storage.models import ContextSummary, Memory, MemoryCategory
from claude_memory.utils.formatting import estimate_tokens

logger = logging.getLogger(__name__)

# Display names for memory categories
_CATEGORY_TITLES: dict[str, str] = {
    "decision": "Architectural Decisions",
    "code_change": "Code Changes",
    "bug_fix": "Bug Fixes",
    "config": "Configuration",
    "error_resolution": "Error Resolutions",
    "preference": "Preferences",
    "discussion": "Discussions",
}

# Priority order for categories in the summary
_CATEGORY_PRIORITY: list[MemoryCategory] = [
    "decision",
    "bug_fix",
    "error_resolution",
    "config",
    "code_change",
    "preference",
    "discussion",
]


class Summarizer:
    """Generate context summaries for projects.

    Produces markdown-formatted summaries suitable for injection into
    CLAUDE.md files or system prompts. Respects a token budget to
    ensure the summary fits within context limits.
    """

    def __init__(self, db: Database, config: Config) -> None:
        self._db = db
        self._config = config

    def generate_summary(
        self,
        project_path: str,
        max_tokens: int | None = None,
    ) -> ContextSummary:
        """Generate a context summary for a project.

        Args:
            project_path: The project path to summarize.
            max_tokens: Maximum token budget. Defaults to config value.

        Returns:
            A ContextSummary with formatted markdown.
        """
        budget = max_tokens or self._config.max_context_tokens

        # Fetch all memories for this project
        memories = self._db.get_memories_by_project(project_path, limit=200)
        if not memories:
            return ContextSummary(
                project_path=project_path,
                summary="No memories recorded for this project yet.",
                memory_count=0,
            )

        # Group by category
        grouped: dict[str, list[Memory]] = defaultdict(list)
        for memory in memories:
            grouped[memory.category].append(memory)

        # Count by category
        categories = {cat: len(mems) for cat, mems in grouped.items()}

        # Build summary sections, respecting token budget
        sections: list[str] = []
        total_tokens = 0

        # Header
        header = f"# Project Context: {project_path}\n\n"
        header += f"*{len(memories)} memories from {len(categories)} categories*\n"
        header_tokens = estimate_tokens(header)
        total_tokens += header_tokens
        sections.append(header)

        # Process categories in priority order
        for category in _CATEGORY_PRIORITY:
            if category not in grouped:
                continue

            cat_memories = grouped[category]
            # Sort by importance (desc) then recency (desc)
            cat_memories.sort(
                key=lambda m: (m.importance, m.created_at or datetime.min),
                reverse=True,
            )

            title = _CATEGORY_TITLES.get(category, category.replace("_", " ").title())
            section = self._format_category_section(title, cat_memories, budget - total_tokens)

            section_tokens = estimate_tokens(section)
            if total_tokens + section_tokens > budget:
                # Try a truncated version
                truncated = self._format_category_section(
                    title,
                    cat_memories[:3],
                    budget - total_tokens,
                )
                truncated_tokens = estimate_tokens(truncated)
                if total_tokens + truncated_tokens <= budget:
                    sections.append(truncated)
                    total_tokens += truncated_tokens
                # Either way, stop adding more categories
                break

            sections.append(section)
            total_tokens += section_tokens

        summary_text = "\n".join(sections)

        return ContextSummary(
            project_path=project_path,
            summary=summary_text,
            memory_count=len(memories),
            categories=categories,
            token_estimate=total_tokens,
        )

    def _format_category_section(
        self,
        title: str,
        memories: list[Memory],
        remaining_tokens: int,
    ) -> str:
        """Format a category section in markdown.

        Includes as many memories as fit within the remaining token budget.
        """
        lines: list[str] = [f"\n## {title}\n"]
        tokens_used = estimate_tokens(lines[0])

        for memory in memories:
            entry = self._format_memory_entry(memory)
            entry_tokens = estimate_tokens(entry)

            if tokens_used + entry_tokens > remaining_tokens:
                remaining = len(memories) - len(lines) + 1
                if remaining > 0:
                    lines.append(f"\n*...and {remaining} more*\n")
                break

            lines.append(entry)
            tokens_used += entry_tokens

        return "\n".join(lines)

    @staticmethod
    def _format_memory_entry(memory: Memory) -> str:
        """Format a single memory as a markdown bullet point."""
        parts: list[str] = []

        # Importance indicator
        if memory.importance >= 0.8:
            importance_marker = "[HIGH]"
        elif memory.importance >= 0.5:
            importance_marker = "[MED]"
        else:
            importance_marker = "[LOW]"

        # Date
        date_str = ""
        if memory.created_at:
            date_str = f" ({memory.created_at.strftime('%Y-%m-%d')})"

        # Content (first line or truncated)
        content = memory.content.split("\n")[0]
        if len(content) > 200:
            content = content[:197] + "..."

        parts.append(f"- {importance_marker} {content}{date_str}")

        # File paths if present
        if memory.file_paths:
            files = ", ".join(memory.file_paths[:3])
            if len(memory.file_paths) > 3:
                files += f" (+{len(memory.file_paths) - 3} more)"
            parts.append(f"  - Files: {files}")

        # Context (if short)
        if memory.context and len(memory.context) <= 100:
            parts.append(f"  - Context: {memory.context}")

        return "\n".join(parts)
