"""Parse Claude Code JSONL session logs.

Claude Code stores session data as JSONL files under
~/.claude/projects/<project-hash>/sessions/<session-id>.jsonl

Each line is a JSON object representing a conversation turn, tool call,
or tool result. This parser extracts the structured conversation flow
and identifies file operations.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """A single tool invocation within a conversation turn."""

    tool_name: str
    arguments: dict[str, object] = field(default_factory=dict)
    result: str | None = None


@dataclass
class ParsedMessage:
    """A single conversation message extracted from a JSONL log."""

    role: str  # "human" or "assistant"
    content: str
    timestamp: datetime | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    files_read: list[str] = field(default_factory=list)
    files_written: list[str] = field(default_factory=list)
    files_edited: list[str] = field(default_factory=list)


@dataclass
class ParsedSession:
    """The full parsed result of a JSONL session log."""

    session_id: str
    project_path: str
    messages: list[ParsedMessage] = field(default_factory=list)
    started_at: datetime | None = None
    ended_at: datetime | None = None
    files_touched: set[str] = field(default_factory=set)
    log_path: str = ""

    @property
    def conversation_text(self) -> str:
        """Concatenate all messages into a single conversation string."""
        parts: list[str] = []
        for msg in self.messages:
            role_label = "Human" if msg.role == "human" else "Assistant"
            parts.append(f"[{role_label}]\n{msg.content}")
        return "\n\n".join(parts)

    @property
    def assistant_messages(self) -> list[ParsedMessage]:
        """Return only assistant messages."""
        return [m for m in self.messages if m.role == "assistant"]

    @property
    def human_messages(self) -> list[ParsedMessage]:
        """Return only human messages."""
        return [m for m in self.messages if m.role == "human"]


class JsonlParser:
    """Parses Claude Code JSONL session log files.

    Handles the various message formats found in Claude Code logs,
    extracting conversation content, tool calls, and file operations.
    """

    def parse_file(self, log_path: Path) -> ParsedSession | None:
        """Parse a single JSONL session log file.

        Args:
            log_path: Path to the .jsonl session log file.

        Returns:
            A ParsedSession, or None if the file cannot be parsed.
        """
        if not log_path.exists():
            logger.warning("Session log not found: %s", log_path)
            return None

        session_id = log_path.stem
        # Project path is derived from the directory structure:
        # ~/.claude/projects/<project-hash>/sessions/<session-id>.jsonl
        project_path = self._infer_project_path(log_path)

        session = ParsedSession(
            session_id=session_id,
            project_path=project_path,
            log_path=str(log_path),
        )

        try:
            with open(log_path, encoding="utf-8") as f:
                for line_num, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        self._process_entry(entry, session)
                    except json.JSONDecodeError:
                        logger.debug(
                            "Skipping malformed JSON at %s:%d", log_path, line_num
                        )
                        continue
        except (OSError, UnicodeDecodeError) as exc:
            logger.error("Failed to read session log %s: %s", log_path, exc)
            return None

        # Set session timestamps from first/last messages
        if session.messages:
            session.started_at = session.messages[0].timestamp
            session.ended_at = session.messages[-1].timestamp

        return session

    def discover_sessions(self, base_path: Path) -> list[Path]:
        """Find all JSONL session log files under the given path.

        Searches the standard Claude Code directory structure:
        <base_path>/<project-hash>/sessions/*.jsonl

        Args:
            base_path: Root path to search (typically ~/.claude/projects/).

        Returns:
            List of paths to JSONL files, sorted by modification time (newest first).
        """
        if not base_path.exists():
            logger.warning("Sessions base path does not exist: %s", base_path)
            return []

        jsonl_files: list[Path] = []
        # Look for the standard structure
        for sessions_dir in base_path.rglob("sessions"):
            if sessions_dir.is_dir():
                for jsonl_file in sessions_dir.glob("*.jsonl"):
                    jsonl_files.append(jsonl_file)

        # Also check for JSONL files directly in subdirectories
        for jsonl_file in base_path.rglob("*.jsonl"):
            if jsonl_file not in jsonl_files:
                jsonl_files.append(jsonl_file)

        # Sort by modification time, newest first
        jsonl_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return jsonl_files

    def _process_entry(self, entry: dict[str, object], session: ParsedSession) -> None:
        """Process a single JSONL entry and add it to the session."""
        # Handle different entry formats from Claude Code logs
        msg_type = entry.get("type", "")
        role = entry.get("role", "")
        timestamp = self._parse_timestamp(entry.get("timestamp"))

        # Direct message entries
        if role in ("human", "user"):
            content = self._extract_content(entry)
            if content:
                msg = ParsedMessage(
                    role="human", content=content, timestamp=timestamp
                )
                session.messages.append(msg)
            return

        if role == "assistant":
            content = self._extract_content(entry)
            tool_calls = self._extract_tool_calls(entry)
            files_read, files_written, files_edited = self._extract_file_ops(
                tool_calls
            )
            session.files_touched.update(files_read + files_written + files_edited)

            if content or tool_calls:
                msg = ParsedMessage(
                    role="assistant",
                    content=content,
                    timestamp=timestamp,
                    tool_calls=tool_calls,
                    files_read=files_read,
                    files_written=files_written,
                    files_edited=files_edited,
                )
                session.messages.append(msg)
            return

        # Handle message-type entries
        if msg_type == "message" or msg_type == "":
            # Try to determine role from content structure
            content = self._extract_content(entry)
            if content:
                inferred_role = "assistant" if "tool_calls" in entry else "human"
                msg = ParsedMessage(
                    role=inferred_role, content=content, timestamp=timestamp
                )
                session.messages.append(msg)

    def _extract_content(self, entry: dict[str, object]) -> str:
        """Extract text content from various entry formats."""
        content = entry.get("content", "")

        # Content can be a string
        if isinstance(content, str):
            return content

        # Content can be a list of content blocks
        if isinstance(content, list):
            text_parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        if isinstance(text, str):
                            text_parts.append(text)
                    elif block.get("type") == "tool_use":
                        # Include tool use context
                        tool_name = block.get("name", "unknown")
                        text_parts.append(f"[Tool: {tool_name}]")
                elif isinstance(block, str):
                    text_parts.append(block)
            return "\n".join(text_parts)

        # Content might be in a "message" wrapper
        message = entry.get("message", {})
        if isinstance(message, dict):
            return self._extract_content(message)

        return ""

    def _extract_tool_calls(self, entry: dict[str, object]) -> list[ToolCall]:
        """Extract tool calls from an assistant message."""
        calls: list[ToolCall] = []
        content = entry.get("content", [])

        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = str(block.get("name", "unknown"))
                    args = block.get("input", {})
                    if not isinstance(args, dict):
                        args = {}
                    calls.append(ToolCall(tool_name=name, arguments=args))

        return calls

    def _extract_file_ops(
        self, tool_calls: list[ToolCall]
    ) -> tuple[list[str], list[str], list[str]]:
        """Extract file operations from tool calls.

        Returns:
            Tuple of (files_read, files_written, files_edited).
        """
        files_read: list[str] = []
        files_written: list[str] = []
        files_edited: list[str] = []

        read_tools = {"Read", "read_file", "cat"}
        write_tools = {"Write", "write_file"}
        edit_tools = {"Edit", "edit_file", "sed"}

        for call in tool_calls:
            file_path = str(call.arguments.get("file_path", ""))
            if not file_path:
                file_path = str(call.arguments.get("path", ""))

            if not file_path:
                continue

            if call.tool_name in read_tools:
                files_read.append(file_path)
            elif call.tool_name in write_tools:
                files_written.append(file_path)
            elif call.tool_name in edit_tools:
                files_edited.append(file_path)

        return files_read, files_written, files_edited

    @staticmethod
    def _parse_timestamp(value: object) -> datetime | None:
        """Parse a timestamp from various formats."""
        if value is None:
            return None
        if isinstance(value, (int, float)):
            try:
                return datetime.fromtimestamp(value)
            except (OSError, ValueError):
                return None
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return None
        return None

    @staticmethod
    def _infer_project_path(log_path: Path) -> str:
        """Infer the project path from the session log file location.

        The directory structure is:
        ~/.claude/projects/<project-hash>/sessions/<session-id>.jsonl

        The project hash encodes the original project path. We store
        the hash as the project path identifier if we can't decode it.
        """
        # Walk up: sessions/ -> <project-hash>/ -> projects/
        sessions_dir = log_path.parent
        project_dir = sessions_dir.parent

        if sessions_dir.name == "sessions":
            return str(project_dir)
        return str(log_path.parent)
