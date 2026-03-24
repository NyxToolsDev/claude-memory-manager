"""Output formatting helpers for CLI display and context generation.

Provides consistent formatting for memories, search results, statistics,
and token estimation across the application.
"""

from __future__ import annotations

from datetime import datetime

from claude_memory.storage.models import Memory, MemoryStats, SearchResult

# Rough estimate: 1 token ~ 4 characters for English text
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in a text string.

    Uses a simple character-count heuristic. For production use,
    consider tiktoken or similar tokenizer.

    Args:
        text: The text to estimate.

    Returns:
        Estimated token count.
    """
    return max(1, len(text) // CHARS_PER_TOKEN)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to fit within a token budget.

    Args:
        text: The text to truncate.
        max_tokens: Maximum token budget.

    Returns:
        Truncated text, with "..." appended if truncation occurred.
    """
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars // 2:
        truncated = truncated[:last_space]
    return truncated + "..."


def format_memory(memory: Memory, verbose: bool = False) -> str:
    """Format a single memory for CLI display.

    Args:
        memory: The memory to format.
        verbose: If True, include additional details.

    Returns:
        Formatted string.
    """
    lines: list[str] = []

    # Category badge and importance
    category_display = memory.category.replace("_", " ").title()
    importance_bar = _importance_bar(memory.importance)

    lines.append(f"[{category_display}] {importance_bar}")

    # Content (first 200 chars for compact view)
    content = memory.content
    if not verbose and len(content) > 200:
        content = content[:197] + "..."
    lines.append(f"  {content}")

    # Metadata
    meta_parts: list[str] = []
    if memory.created_at:
        meta_parts.append(f"Date: {memory.created_at.strftime('%Y-%m-%d %H:%M')}")
    if memory.project_path:
        meta_parts.append(f"Project: {_short_path(memory.project_path)}")
    if meta_parts:
        lines.append(f"  {' | '.join(meta_parts)}")

    if verbose:
        if memory.context:
            lines.append(f"  Context: {memory.context}")
        if memory.file_paths:
            files = ", ".join(memory.file_paths[:5])
            if len(memory.file_paths) > 5:
                files += f" (+{len(memory.file_paths) - 5} more)"
            lines.append(f"  Files: {files}")
        lines.append(f"  ID: {memory.id}")
        lines.append(f"  Accessed: {memory.access_count} times")

    return "\n".join(lines)


def format_search_results(results: list[SearchResult]) -> str:
    """Format search results for CLI display.

    Args:
        results: List of SearchResult objects.

    Returns:
        Formatted string with numbered results.
    """
    if not results:
        return "No results found."

    lines: list[str] = []
    for i, result in enumerate(results, start=1):
        score_pct = f"{result.score * 100:.0f}%"
        match_label = result.match_type.upper()

        lines.append(f"\n--- Result {i} [{match_label} {score_pct}] ---")
        lines.append(format_memory(result.memory, verbose=False))

    return "\n".join(lines)


def format_stats(stats: MemoryStats) -> str:
    """Format memory statistics for CLI display.

    Args:
        stats: MemoryStats object.

    Returns:
        Formatted statistics string.
    """
    lines: list[str] = []

    lines.append("=== Memory Database Statistics ===")
    lines.append("")
    lines.append(f"  Total memories:  {stats.total_memories:,}")
    lines.append(f"  Total sessions:  {stats.total_sessions:,}")
    lines.append(f"  Total projects:  {stats.total_projects:,}")
    lines.append(f"  Database size:   {_format_bytes(stats.database_size_bytes)}")

    if stats.oldest_memory:
        lines.append(f"  Oldest memory:   {stats.oldest_memory.strftime('%Y-%m-%d')}")
    if stats.newest_memory:
        lines.append(f"  Newest memory:   {stats.newest_memory.strftime('%Y-%m-%d')}")

    if stats.by_category:
        lines.append("")
        lines.append("  By Category:")
        for cat, count in sorted(stats.by_category.items(), key=lambda x: x[1], reverse=True):
            display_cat = cat.replace("_", " ").title()
            lines.append(f"    {display_cat:<22} {count:>6,}")

    if stats.by_project:
        lines.append("")
        lines.append("  By Project:")
        for proj, count in sorted(stats.by_project.items(), key=lambda x: x[1], reverse=True):
            short = _short_path(proj)
            lines.append(f"    {short:<40} {count:>6,}")

    return "\n".join(lines)


def format_session_list(
    sessions: list[dict[str, object]],
) -> str:
    """Format a list of sessions for CLI display.

    Args:
        sessions: List of session data dictionaries.

    Returns:
        Formatted string.
    """
    if not sessions:
        return "No sessions found."

    lines: list[str] = []
    lines.append(f"{'Session ID':<40} {'Project':<30} {'Date':<12} {'Memories':<8}")
    lines.append("-" * 90)

    for session in sessions:
        sid = str(session.get("id", ""))[:38]
        project = _short_path(str(session.get("project_path", "")))[:28]
        date = ""
        started_at = session.get("started_at")
        if isinstance(started_at, datetime):
            date = started_at.strftime("%Y-%m-%d")
        elif isinstance(started_at, str):
            date = started_at[:10]
        mem_count = str(session.get("memory_count", "?"))

        lines.append(f"{sid:<40} {project:<30} {date:<12} {mem_count:<8}")

    return "\n".join(lines)


def _importance_bar(importance: float) -> str:
    """Render importance as a visual bar."""
    filled = round(importance * 5)
    return "[" + "#" * filled + "." * (5 - filled) + f"] {importance:.1f}"


def _short_path(path: str) -> str:
    """Shorten a long path for display."""
    if len(path) <= 40:
        return path
    parts = path.replace("\\", "/").split("/")
    if len(parts) <= 2:
        return path
    return f".../{'/'.join(parts[-2:])}"


def _format_bytes(size: int) -> str:
    """Format byte size as human-readable string."""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    if size < 1024 * 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    return f"{size / (1024 * 1024 * 1024):.1f} GB"
