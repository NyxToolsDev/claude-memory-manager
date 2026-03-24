"""MCP server for Claude Memory Manager.

Exposes memory operations as MCP tools via stdio transport, allowing
Claude Desktop and other MCP clients to search, recall, and save
memories directly.

Tools:
- memory_search: Semantic + keyword search across memories
- memory_recall: Generate a formatted context summary for a project
- memory_save: Store a new memory directly
- memory_stats: Retrieve database statistics
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from claude_memory.config import Config
from claude_memory.core.embedder import Embedder
from claude_memory.core.retriever import Retriever
from claude_memory.core.summarizer import Summarizer
from claude_memory.storage.database import Database
from claude_memory.storage.models import Memory, MemoryCategory
from claude_memory.utils.formatting import format_search_results, format_stats

logger = logging.getLogger(__name__)


def _create_server(config: Config) -> Server:
    """Create and configure the MCP server with all tools."""
    server = Server("claude-memory-manager")

    db = Database(config.database_path)
    embedder = Embedder(config)
    retriever = Retriever(db, embedder)
    summarizer = Summarizer(db, config)

    _embedder_initialized = False

    async def _ensure_embedder() -> None:
        nonlocal _embedder_initialized
        if not _embedder_initialized:
            await embedder.initialize()
            _embedder_initialized = True

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="memory_search",
                description=(
                    "Search across all stored memories using hybrid semantic + keyword search. "
                    "Returns the most relevant memories with relevance scores."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query text.",
                        },
                        "project": {
                            "type": "string",
                            "description": "Optional: filter results to a specific project path.",
                        },
                        "category": {
                            "type": "string",
                            "description": (
                                "Optional: filter by memory category. "
                                "One of: decision, code_change, bug_fix, config, "
                                "error_resolution, preference, discussion."
                            ),
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results (default: 5).",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="memory_recall",
                description=(
                    "Generate a formatted context summary for a specific project. "
                    "Returns a markdown summary of all relevant memories grouped by category."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "The project path to generate context for.",
                        },
                        "max_tokens": {
                            "type": "integer",
                            "description": "Maximum tokens for the summary (default: from config).",
                        },
                    },
                    "required": ["project_path"],
                },
            ),
            Tool(
                name="memory_save",
                description=(
                    "Save a new memory directly to the database. "
                    "Use this to record important decisions, patterns, or context."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "The memory content to save.",
                        },
                        "category": {
                            "type": "string",
                            "description": (
                                "Memory category. One of: decision, code_change, bug_fix, "
                                "config, error_resolution, preference, discussion."
                            ),
                            "default": "discussion",
                        },
                        "project": {
                            "type": "string",
                            "description": "The project path this memory belongs to.",
                        },
                        "importance": {
                            "type": "number",
                            "description": "Importance score from 0.0 to 1.0 (default: 0.5).",
                            "default": 0.5,
                        },
                    },
                    "required": ["content", "project"],
                },
            ),
            Tool(
                name="memory_stats",
                description="Get statistics about the memory database — counts, categories, projects, size.",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:  # type: ignore[type-arg]
        await _ensure_embedder()

        try:
            if name == "memory_search":
                return await _handle_search(arguments, retriever)
            elif name == "memory_recall":
                return await _handle_recall(arguments, summarizer)
            elif name == "memory_save":
                return await _handle_save(arguments, db, embedder)
            elif name == "memory_stats":
                return _handle_stats(db)
            else:
                return [TextContent(type="text", text=f"Unknown tool: {name}")]
        except Exception as exc:
            logger.exception("Error handling tool call: %s", name)
            return [TextContent(type="text", text=f"Error: {exc}")]

    return server


async def _handle_search(
    arguments: dict,  # type: ignore[type-arg]
    retriever: Retriever,
) -> list[TextContent]:
    """Handle the memory_search tool call."""
    query = arguments.get("query", "")
    project = arguments.get("project")
    category = arguments.get("category")
    limit = arguments.get("limit", 5)

    results = await retriever.search(
        query=query,
        project_path=project,
        category=category,
        limit=limit,
    )

    if not results:
        return [TextContent(type="text", text="No memories found matching your query.")]

    output = format_search_results(results)
    return [TextContent(type="text", text=output)]


async def _handle_recall(
    arguments: dict,  # type: ignore[type-arg]
    summarizer: Summarizer,
) -> list[TextContent]:
    """Handle the memory_recall tool call."""
    project_path = arguments.get("project_path", "")
    max_tokens = arguments.get("max_tokens")

    summary = summarizer.generate_summary(project_path, max_tokens=max_tokens)
    return [TextContent(type="text", text=summary.summary)]


async def _handle_save(
    arguments: dict,  # type: ignore[type-arg]
    db: Database,
    embedder: Embedder,
) -> list[TextContent]:
    """Handle the memory_save tool call."""
    content = arguments.get("content", "")
    category: MemoryCategory = arguments.get("category", "discussion")
    project = arguments.get("project", "unknown")
    importance = arguments.get("importance", 0.5)

    # Generate embedding
    embedding_vec = await embedder.embed_text(content)
    embedding_bytes = embedder.embed_to_bytes(embedding_vec)

    memory = Memory(
        id=str(uuid.uuid4()),
        project_path=project,
        category=category,
        content=content,
        importance=importance,
        embedding=embedding_bytes,
        created_at=datetime.utcnow(),
    )

    db.insert_memory(memory)

    return [
        TextContent(
            type="text",
            text=f"Memory saved successfully.\nID: {memory.id}\nCategory: {category}\nProject: {project}",
        )
    ]


def _handle_stats(db: Database) -> list[TextContent]:
    """Handle the memory_stats tool call."""
    stats = db.get_stats()
    output = format_stats(stats)
    return [TextContent(type="text", text=output)]


async def run_server(config: Config) -> None:
    """Run the MCP server with stdio transport.

    This is the main entry point for the claude-memory-mcp console script.
    """
    server = _create_server(config)

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    """Entry point for the claude-memory-mcp console script."""
    import asyncio

    config = Config.load()
    asyncio.run(run_server(config))


if __name__ == "__main__":
    main()
