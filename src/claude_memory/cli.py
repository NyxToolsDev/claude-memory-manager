"""Click-based CLI for Claude Memory Manager.

Provides commands for initializing the database, ingesting session logs,
searching memories, generating context summaries, and managing the
memory store.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from claude_memory import __version__
from claude_memory.config import Config
from claude_memory.core.embedder import Embedder
from claude_memory.core.indexer import Indexer
from claude_memory.core.retriever import Retriever
from claude_memory.core.summarizer import Summarizer
from claude_memory.storage.database import Database
from claude_memory.utils.formatting import (
    format_memory,
    format_search_results,
    format_stats,
)

console = Console()
logger = logging.getLogger(__name__)


def _run_async(coro):  # type: ignore[no-untyped-def]
    """Run an async coroutine from synchronous Click command."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # If already in an async context, create a new loop in a thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def _setup_logging(level: str) -> None:
    """Configure logging for the CLI."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
@click.version_option(version=__version__, prog_name="claude-memory")
@click.option("--config", "config_path", type=click.Path(exists=False), default=None,
              help="Path to config file.")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.pass_context
def main(ctx: click.Context, config_path: str | None, verbose: bool) -> None:
    """Claude Memory Manager — cross-session memory for Claude Code.

    Automatically captures decisions, code changes, and context from
    Claude Code sessions and retrieves relevant context for new sessions.
    """
    ctx.ensure_object(dict)

    config = Config.load(Path(config_path) if config_path else None)
    if verbose:
        config.log_level = "DEBUG"

    _setup_logging(config.log_level)
    ctx.obj["config"] = config


def _get_config(ctx: click.Context) -> Config:
    return ctx.obj["config"]


# ── init ───────────────────────────────────────────────────────────────


@main.command()
@click.pass_context
def init(ctx: click.Context) -> None:
    """Initialize the SQLite memory database."""
    config = _get_config(ctx)
    config.ensure_directories()

    db = Database(config.database_path)
    _ = db.conn  # Triggers migration
    db.close()

    console.print(f"[green]Database initialized at:[/green] {config.database_path}")
    console.print(f"[green]Session logs path:[/green] {config.claude_sessions_path}")

    # Save config
    config.save()
    console.print(f"[green]Config saved to:[/green] {config.database_path.parent / 'config.json'}")


# ── ingest ─────────────────────────────────────────────────────────────


@main.command()
@click.argument("path", required=False, type=click.Path(exists=True))
@click.option("--watch", is_flag=True, help="Watch for new sessions and auto-ingest.")
@click.pass_context
def ingest(ctx: click.Context, path: str | None, watch: bool) -> None:
    """Ingest session logs from PATH (default: ~/.claude/projects/).

    Parses JSONL session files, extracts memories, generates embeddings,
    and stores everything in the database. Skips already-indexed sessions.
    """
    config = _get_config(ctx)
    ingest_path = Path(path) if path else config.claude_sessions_path

    if not ingest_path.exists():
        console.print(f"[red]Path does not exist:[/red] {ingest_path}")
        sys.exit(1)

    if watch:
        _run_async(_watch_and_ingest(config, ingest_path))
    else:
        _run_async(_do_ingest(config, ingest_path))


async def _do_ingest(config: Config, path: Path) -> None:
    """Perform a one-time ingest of session logs."""
    db = Database(config.database_path)
    embedder = Embedder(config)
    await embedder.initialize()
    indexer = Indexer(db, embedder, config)

    console.print(f"[blue]Ingesting sessions from:[/blue] {path}")

    try:
        result = await indexer.index_path(path)
        console.print(f"\n[green]{result}[/green]")

        if result.errors:
            console.print(f"\n[yellow]Errors ({len(result.errors)}):[/yellow]")
            for error in result.errors[:10]:
                console.print(f"  - {error}")
    finally:
        db.close()


async def _watch_and_ingest(config: Config, path: Path) -> None:
    """Watch a directory and ingest new sessions as they appear."""
    db = Database(config.database_path)
    embedder = Embedder(config)
    await embedder.initialize()
    indexer = Indexer(db, embedder, config)

    console.print(
        f"[blue]Watching for new sessions in:[/blue] {path}\n"
        f"  Poll interval: {config.watch_interval_seconds}s\n"
        f"  Press Ctrl+C to stop."
    )

    try:
        while True:
            result = await indexer.index_path(path)
            if result.memories_created > 0:
                console.print(
                    f"[green][{datetime.now().strftime('%H:%M:%S')}] "
                    f"{result.memories_created} new memories indexed[/green]"
                )

            await asyncio.sleep(config.watch_interval_seconds)
    except KeyboardInterrupt:
        console.print("\n[yellow]Watch mode stopped.[/yellow]")
    finally:
        db.close()


# ── search ─────────────────────────────────────────────────────────────


@main.command()
@click.argument("query")
@click.option("--project", "-p", default=None, help="Filter by project path.")
@click.option("--category", "-c", default=None, help="Filter by category.")
@click.option("--limit", "-n", default=5, help="Max number of results.")
@click.pass_context
def search(
    ctx: click.Context,
    query: str,
    project: str | None,
    category: str | None,
    limit: int,
) -> None:
    """Search memories using hybrid semantic + keyword search."""
    config = _get_config(ctx)
    _run_async(_do_search(config, query, project, category, limit))


async def _do_search(
    config: Config,
    query: str,
    project: str | None,
    category: str | None,
    limit: int,
) -> None:
    """Execute a search and display results."""
    db = Database(config.database_path)
    embedder = Embedder(config)
    await embedder.initialize()
    retriever = Retriever(db, embedder)

    try:
        results = await retriever.search(
            query=query,
            project_path=project,
            category=category,
            limit=limit,
        )
        output = format_search_results(results)
        console.print(output)
    finally:
        db.close()


# ── context ────────────────────────────────────────────────────────────


@main.command()
@click.argument("project_path", required=False)
@click.option("--max-tokens", "-t", default=None, type=int,
              help="Maximum tokens for the summary.")
@click.pass_context
def context(ctx: click.Context, project_path: str | None, max_tokens: int | None) -> None:
    """Generate a context summary for a project.

    If no PROJECT_PATH is given, lists all available projects.
    """
    config = _get_config(ctx)
    db = Database(config.database_path)

    try:
        if not project_path:
            projects = db.list_projects()
            if not projects:
                console.print("[yellow]No projects indexed yet. Run 'ingest' first.[/yellow]")
                return

            table = Table(title="Indexed Projects")
            table.add_column("Path", style="cyan")
            table.add_column("Memories", justify="right")
            table.add_column("Last Indexed", style="green")

            for proj in projects:
                date_str = proj.last_indexed_at.strftime("%Y-%m-%d") if proj.last_indexed_at else "—"
                table.add_row(proj.path, str(proj.memory_count), date_str)

            console.print(table)
            return

        summarizer = Summarizer(db, config)
        summary = summarizer.generate_summary(project_path, max_tokens=max_tokens)
        console.print(summary.summary)
        console.print(
            f"\n[dim]({summary.memory_count} memories, ~{summary.token_estimate} tokens)[/dim]"
        )
    finally:
        db.close()


# ── list ───────────────────────────────────────────────────────────────


@main.command(name="list")
@click.option("--project", "-p", default=None, help="Filter by project path.")
@click.pass_context
def list_sessions(ctx: click.Context, project: str | None) -> None:
    """List all indexed sessions with project, date, and memory count."""
    config = _get_config(ctx)
    db = Database(config.database_path)

    try:
        sessions = db.list_sessions(project_path=project)

        if not sessions:
            console.print("[yellow]No sessions found. Run 'ingest' first.[/yellow]")
            return

        table = Table(title="Indexed Sessions")
        table.add_column("Session ID", style="cyan", max_width=38)
        table.add_column("Project", style="blue", max_width=30)
        table.add_column("Started", style="green")
        table.add_column("Summary", max_width=40)

        for session in sessions:
            sid = session.id[:36] + "..." if len(session.id) > 36 else session.id
            project_name = session.project_path.split("/")[-1] if "/" in session.project_path else session.project_path.split("\\")[-1]
            started = session.started_at.strftime("%Y-%m-%d %H:%M") if session.started_at else "—"
            summary = (session.summary or "—")[:40]

            table.add_row(sid, project_name, started, summary)

        console.print(table)
    finally:
        db.close()


# ── stats ──────────────────────────────────────────────────────────────


@main.command()
@click.pass_context
def stats(ctx: click.Context) -> None:
    """Display memory database statistics."""
    config = _get_config(ctx)
    db = Database(config.database_path)

    try:
        memory_stats = db.get_stats()
        output = format_stats(memory_stats)
        console.print(output)
    finally:
        db.close()


# ── prune ──────────────────────────────────────────────────────────────


@main.command()
@click.option("--older-than", required=True,
              help="Remove memories older than this duration (e.g., 90d, 6m, 1y).")
@click.option("--dry-run", is_flag=True, help="Show what would be removed without deleting.")
@click.confirmation_option(prompt="Are you sure you want to prune memories?")
@click.pass_context
def prune(ctx: click.Context, older_than: str, dry_run: bool) -> None:
    """Remove old memories from the database."""
    config = _get_config(ctx)

    cutoff = _parse_duration(older_than)
    if cutoff is None:
        console.print("[red]Invalid duration format. Use: 30d, 6m, 1y[/red]")
        sys.exit(1)

    db = Database(config.database_path)

    try:
        if dry_run:
            # Count what would be removed
            all_memories = db.get_all_memories(limit=100_000)
            count = sum(
                1 for m in all_memories
                if m.created_at and m.created_at < cutoff
            )
            console.print(
                f"[yellow]Would remove {count} memories older than {older_than}[/yellow]"
            )
        else:
            removed = db.prune_memories(cutoff)
            console.print(f"[green]Removed {removed} memories older than {older_than}[/green]")
    finally:
        db.close()


# ── export ─────────────────────────────────────────────────────────────


@main.command()
@click.option("--output", "-o", default=None, type=click.Path(),
              help="Output file path (default: stdout).")
@click.option("--project", "-p", default=None, help="Filter by project path.")
@click.pass_context
def export(ctx: click.Context, output: str | None, project: str | None) -> None:
    """Export all memories as JSON."""
    config = _get_config(ctx)
    db = Database(config.database_path)

    try:
        if project:
            memories = db.get_memories_by_project(project, limit=100_000)
        else:
            memories = db.get_all_memories(limit=100_000)

        data = []
        for memory in memories:
            entry = memory.model_dump(mode="json")
            # Remove binary embedding data from export
            entry.pop("embedding", None)
            data.append(entry)

        json_output = json.dumps(data, indent=2, default=str)

        if output:
            with open(output, "w", encoding="utf-8") as f:
                f.write(json_output)
            console.print(f"[green]Exported {len(data)} memories to {output}[/green]")
        else:
            click.echo(json_output)

    finally:
        db.close()


# ── serve ──────────────────────────────────────────────────────────────


@main.command()
@click.pass_context
def serve(ctx: click.Context) -> None:
    """Start MCP server mode for integration with Claude Desktop."""
    config = _get_config(ctx)
    console.print("[blue]Starting MCP server...[/blue]")

    from claude_memory.mcp_server import run_server

    _run_async(run_server(config))


# ── Helpers ────────────────────────────────────────────────────────────


def _parse_duration(duration_str: str) -> datetime | None:
    """Parse a human-readable duration like '90d', '6m', '1y' into a cutoff datetime."""
    duration_str = duration_str.strip().lower()

    try:
        if duration_str.endswith("d"):
            days = int(duration_str[:-1])
            return datetime.utcnow() - timedelta(days=days)
        if duration_str.endswith("m"):
            months = int(duration_str[:-1])
            return datetime.utcnow() - timedelta(days=months * 30)
        if duration_str.endswith("y"):
            years = int(duration_str[:-1])
            return datetime.utcnow() - timedelta(days=years * 365)
        if duration_str.endswith("w"):
            weeks = int(duration_str[:-1])
            return datetime.utcnow() - timedelta(weeks=weeks)
    except ValueError:
        return None

    return None


if __name__ == "__main__":
    main()
