# Changelog

All notable changes to Claude Memory Manager will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-03-23

### Added

- Initial release of Claude Memory Manager
- CLI with commands: init, ingest, search, context, list, stats, prune, export, serve
- JSONL session log parser for Claude Code sessions
- Code diff parser for extracting change context
- Memory extraction with category classification and importance scoring
- Embedding generation via Anthropic/Voyage API and local sentence-transformers fallback
- SQLite storage with FTS5 full-text search
- Hybrid retrieval combining semantic search and keyword matching
- Context summarizer with configurable token limits
- MCP server with tools: memory_search, memory_recall, memory_save, memory_stats
- MCP resources: memory://projects, memory://recent
- Lemon Squeezy license validation
- Rich terminal output formatting
- Watch mode for automatic session ingestion
- Export to JSON
- Memory pruning by age
