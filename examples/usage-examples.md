# Usage Examples

## Getting Started

### Initialize and Ingest

```bash
# Initialize the database
claude-memory init

# Ingest all Claude Code session logs
claude-memory ingest

# Check what was indexed
claude-memory stats
```

### Basic Search

```bash
# Find memories about authentication
claude-memory search "authentication"

# Search within a specific project
claude-memory search "database schema" -p /home/user/projects/my-app

# Search for bug fixes only
claude-memory search "login error" -c bug_fix

# Get more results
claude-memory search "API design" -n 10
```

### Context Summaries

```bash
# List all projects
claude-memory context

# Get context for a specific project
claude-memory context /home/user/projects/my-app

# Generate a shorter summary
claude-memory context /home/user/projects/my-app -t 1000
```

### Managing Memories

```bash
# List all indexed sessions
claude-memory list

# Filter sessions by project
claude-memory list -p /home/user/projects/my-app

# View database statistics
claude-memory stats

# Export all memories to JSON
claude-memory export -o memories.json

# Export one project's memories
claude-memory export -p /home/user/projects/my-app -o project-memories.json

# Remove memories older than 6 months
claude-memory prune --older-than 6m
```

### Watch Mode

```bash
# Auto-ingest new sessions as they appear
claude-memory ingest --watch
```

This polls the sessions directory every 30 seconds (configurable) and ingests any new sessions automatically.

## MCP Integration

### Claude Desktop Setup

Add this to your Claude Desktop configuration:

```json
{
  "mcpServers": {
    "claude-memory": {
      "command": "claude-memory-mcp",
      "args": []
    }
  }
}
```

### Using Memory Tools in Claude Desktop

Once the MCP server is connected, you can ask Claude Desktop:

- "Search my memories for how I set up authentication"
- "What do you remember about the database schema for my-app?"
- "Save this decision: We're using PostgreSQL for the main database"
- "Show me the memory database statistics"

### Example MCP Tool Calls

**memory_search:**
```json
{
  "query": "authentication setup",
  "project": "/home/user/projects/my-app",
  "category": "decision",
  "limit": 5
}
```

**memory_recall:**
```json
{
  "project_path": "/home/user/projects/my-app",
  "max_tokens": 2000
}
```

**memory_save:**
```json
{
  "content": "Chose React Query over SWR for data fetching because it has better devtools and mutation support",
  "category": "decision",
  "project": "/home/user/projects/my-app",
  "importance": 0.8
}
```

**memory_stats:**
```json
{}
```

## Configuration Examples

### Using Voyage AI Embeddings

```bash
export VOYAGE_API_KEY="your-key-here"
export CLAUDE_MEMORY_EMBEDDING_PROVIDER="voyage"

claude-memory init
claude-memory ingest
```

### Custom Paths

```bash
export CLAUDE_SESSIONS_PATH="/custom/path/to/sessions"
export CLAUDE_MEMORY_DB_PATH="/custom/path/memory.db"

claude-memory init
```

### Verbose Logging

```bash
claude-memory -v ingest
claude-memory -v search "query"
```

## Typical Workflow

1. **Start of day:** Run `claude-memory ingest` to capture overnight sessions
2. **Before starting work:** Run `claude-memory context /path/to/project` to refresh your memory
3. **During work:** The MCP server provides context to Claude Desktop automatically
4. **End of day:** Sessions are ready for tomorrow's ingest

Or, run `claude-memory ingest --watch` in the background for continuous ingestion.
