"""Extract meaningful memories from parsed Claude Code sessions.

Scans conversation content for architectural decisions, code changes,
bug fixes, configuration choices, and error resolutions. Each extracted
memory is scored for importance and tagged with a category.
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field

from claude_memory.parsers.jsonl_parser import ParsedMessage, ParsedSession
from claude_memory.storage.models import Memory, MemoryCategory

logger = logging.getLogger(__name__)


@dataclass
class ExtractionPattern:
    """A pattern used to identify a specific type of memory in conversation text."""

    category: MemoryCategory
    patterns: list[re.Pattern[str]]
    base_importance: float = 0.5
    description: str = ""


# Patterns that signal architectural decisions
_DECISION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"I(?:'ll| will) use (\S+) (?:because|since|for)", re.IGNORECASE),
    re.compile(r"(?:decided|choosing|going with|let's use|we should use) (\S+)", re.IGNORECASE),
    re.compile(r"the (?:best|right|better) (?:approach|way|solution|choice) is", re.IGNORECASE),
    re.compile(r"(?:architecture|design) decision:?\s*", re.IGNORECASE),
    re.compile(r"(?:instead of|rather than) .+, (?:I'll|we'll|let's)", re.IGNORECASE),
    re.compile(r"trade-?off(?:s)? (?:between|here|is)", re.IGNORECASE),
]

# Patterns that signal bug fixes
_BUG_FIX_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:the )?(?:bug|issue|problem) (?:was|is|caused by)", re.IGNORECASE),
    re.compile(r"(?:root cause|fixed by|the fix|resolved by)", re.IGNORECASE),
    re.compile(r"(?:this fixes|this resolves|this addresses)", re.IGNORECASE),
    re.compile(r"(?:was failing|was broken|wasn't working) because", re.IGNORECASE),
    re.compile(r"(?:race condition|null pointer|off-by-one|memory leak)", re.IGNORECASE),
    re.compile(r"(?:regression|stack trace|traceback|exception)", re.IGNORECASE),
]

# Patterns that signal configuration changes
_CONFIG_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:set|configure|config|setting|enabled?|disabled?) .+(?:to|=)", re.IGNORECASE),
    re.compile(r"(?:\.env|environment variable|config file|\.toml|\.yaml|\.json)", re.IGNORECASE),
    re.compile(r"(?:port|host|url|endpoint|api[_-]?key|secret|token)", re.IGNORECASE),
    re.compile(r"(?:added?|updated?|changed?) (?:the )?(?:config|setting|option)", re.IGNORECASE),
]

# Patterns that signal error resolutions
_ERROR_RESOLUTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:error|Error|ERROR):?\s+.+", re.IGNORECASE),
    re.compile(r"(?:the solution|to fix this|workaround|resolved this)", re.IGNORECASE),
    re.compile(r"(?:ModuleNotFoundError|ImportError|SyntaxError|TypeError|ValueError)", re.IGNORECASE),
    re.compile(r"(?:npm ERR|pip install .+ failed|build failed)", re.IGNORECASE),
    re.compile(r"(?:the error was|this error occurs when|error message)", re.IGNORECASE),
]

# Patterns that signal code changes worth remembering
_CODE_CHANGE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:created|added|wrote|implemented) (?:a |the )?(?:new )?(?:file|module|class|function|component)", re.IGNORECASE),
    re.compile(r"(?:refactored|restructured|reorganized|moved|renamed)", re.IGNORECASE),
    re.compile(r"(?:updated|modified|changed) (?:the )?(?:import|export|interface|type|schema)", re.IGNORECASE),
    re.compile(r"\[Tool: (?:Write|Edit)\]", re.IGNORECASE),
]

EXTRACTION_PATTERNS: list[ExtractionPattern] = [
    ExtractionPattern(
        category="decision",
        patterns=_DECISION_PATTERNS,
        base_importance=0.8,
        description="Architectural or design decision",
    ),
    ExtractionPattern(
        category="bug_fix",
        patterns=_BUG_FIX_PATTERNS,
        base_importance=0.7,
        description="Bug identification and fix",
    ),
    ExtractionPattern(
        category="error_resolution",
        patterns=_ERROR_RESOLUTION_PATTERNS,
        base_importance=0.6,
        description="Error encountered and resolved",
    ),
    ExtractionPattern(
        category="config",
        patterns=_CONFIG_PATTERNS,
        base_importance=0.5,
        description="Configuration or environment change",
    ),
    ExtractionPattern(
        category="code_change",
        patterns=_CODE_CHANGE_PATTERNS,
        base_importance=0.5,
        description="Significant code change",
    ),
]


@dataclass
class ExtractedMemory:
    """A memory candidate extracted from conversation text before storage."""

    category: MemoryCategory
    content: str
    context: str
    importance: float
    file_paths: list[str] = field(default_factory=list)
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.content.encode("utf-8")).hexdigest()


class MemoryExtractor:
    """Extract meaningful memories from parsed Claude Code sessions.

    Analyzes conversation content for decisions, code changes, bug fixes,
    configuration changes, and error resolutions. Each extracted memory is
    scored for importance.
    """

    def __init__(
        self,
        min_importance: float = 0.3,
        min_content_length: int = 20,
        max_content_length: int = 2000,
    ) -> None:
        self._min_importance = min_importance
        self._min_content_length = min_content_length
        self._max_content_length = max_content_length

    def extract_from_session(self, session: ParsedSession) -> list[Memory]:
        """Extract all memories from a parsed session.

        Args:
            session: A fully parsed session with messages.

        Returns:
            List of Memory objects ready for storage.
        """
        extracted: list[ExtractedMemory] = []
        seen_hashes: set[str] = set()

        for msg in session.assistant_messages:
            memories = self._extract_from_message(msg, session)
            for mem in memories:
                if mem.content_hash not in seen_hashes and mem.importance >= self._min_importance:
                    seen_hashes.add(mem.content_hash)
                    extracted.append(mem)

        # If no pattern-matched memories, extract a session-level discussion summary
        if not extracted and len(session.messages) >= 2:
            discussion = self._extract_discussion_summary(session)
            if discussion is not None:
                extracted.append(discussion)

        return [
            self._to_memory(em, session)
            for em in extracted
        ]

    def _extract_from_message(
        self,
        msg: ParsedMessage,
        session: ParsedSession,
    ) -> list[ExtractedMemory]:
        """Extract memories from a single assistant message."""
        results: list[ExtractedMemory] = []

        if len(msg.content) < self._min_content_length:
            return results

        # Split into paragraphs for finer-grained extraction
        paragraphs = self._split_into_paragraphs(msg.content)

        for paragraph in paragraphs:
            if len(paragraph) < self._min_content_length:
                continue

            matched = self._match_patterns(paragraph)
            if matched is not None:
                # Collect file paths from the message
                file_paths = list(
                    set(msg.files_read + msg.files_written + msg.files_edited)
                )

                # Adjust importance based on signals
                importance = self._calculate_importance(
                    matched.base_importance, paragraph, msg, session
                )

                content = self._truncate(paragraph, self._max_content_length)
                context = self._build_context(msg, session)

                results.append(
                    ExtractedMemory(
                        category=matched.category,
                        content=content,
                        context=context,
                        importance=importance,
                        file_paths=file_paths,
                    )
                )

        # Also extract file-operation memories for Write/Edit tool calls
        if msg.files_written or msg.files_edited:
            file_mem = self._extract_file_operation_memory(msg, session)
            if file_mem is not None:
                results.append(file_mem)

        return results

    def _match_patterns(self, text: str) -> ExtractionPattern | None:
        """Find the first matching extraction pattern for the text.

        Returns the highest-priority (highest base_importance) matching pattern.
        """
        matches: list[ExtractionPattern] = []

        for pattern_group in EXTRACTION_PATTERNS:
            for pattern in pattern_group.patterns:
                if pattern.search(text):
                    matches.append(pattern_group)
                    break  # One match per pattern group is enough

        if not matches:
            return None

        # Return the highest-importance match
        matches.sort(key=lambda p: p.base_importance, reverse=True)
        return matches[0]

    def _calculate_importance(
        self,
        base: float,
        text: str,
        msg: ParsedMessage,
        session: ParsedSession,
    ) -> float:
        """Calculate memory importance from 0.0 to 1.0.

        Adjusts the base importance based on signals like:
        - File operations (higher if files were modified)
        - Content length (longer explanations tend to be more important)
        - Multiple pattern matches (more signals = more important)
        - Position in conversation (later messages refine earlier ones)
        """
        importance = base

        # Boost for file modifications
        if msg.files_written or msg.files_edited:
            importance += 0.1

        # Boost for longer, more detailed content
        if len(text) > 200:
            importance += 0.05
        if len(text) > 500:
            importance += 0.05

        # Boost for multiple file operations
        total_files = len(set(msg.files_read + msg.files_written + msg.files_edited))
        if total_files > 3:
            importance += 0.05

        # Slight boost for messages with tool calls (concrete actions)
        if msg.tool_calls:
            importance += 0.05

        return min(importance, 1.0)

    def _extract_file_operation_memory(
        self,
        msg: ParsedMessage,
        session: ParsedSession,
    ) -> ExtractedMemory | None:
        """Create a memory for significant file operations."""
        files = list(set(msg.files_written + msg.files_edited))
        if not files:
            return None

        # Build a summary of what was done to files
        parts: list[str] = []
        if msg.files_written:
            parts.append(f"Created: {', '.join(msg.files_written[:5])}")
        if msg.files_edited:
            parts.append(f"Modified: {', '.join(msg.files_edited[:5])}")

        content = "; ".join(parts)

        # Only create if we have enough context
        if len(content) < self._min_content_length:
            return None

        # Add the relevant assistant text as context
        context_text = self._truncate(msg.content, 500) if msg.content else ""

        return ExtractedMemory(
            category="code_change",
            content=content,
            context=context_text,
            importance=0.5,
            file_paths=files,
        )

    def _extract_discussion_summary(
        self,
        session: ParsedSession,
    ) -> ExtractedMemory | None:
        """Create a discussion-level summary when no specific patterns matched."""
        # Grab the first substantive assistant message
        for msg in session.assistant_messages:
            if len(msg.content) >= self._min_content_length:
                content = self._truncate(msg.content, self._max_content_length)
                return ExtractedMemory(
                    category="discussion",
                    content=content,
                    context=f"Session {session.session_id} discussion",
                    importance=0.3,
                    file_paths=list(session.files_touched)[:10],
                )
        return None

    def _build_context(self, msg: ParsedMessage, session: ParsedSession) -> str:
        """Build context string from surrounding conversation."""
        # Find this message's index
        idx = -1
        for i, m in enumerate(session.messages):
            if m is msg:
                idx = i
                break

        parts: list[str] = []

        # Include the preceding human message for context
        if idx > 0:
            prev = session.messages[idx - 1]
            if prev.role == "human":
                parts.append(f"User asked: {self._truncate(prev.content, 200)}")

        parts.append(f"Project: {session.project_path}")

        if msg.files_read:
            parts.append(f"Files read: {', '.join(msg.files_read[:5])}")
        if msg.files_written:
            parts.append(f"Files written: {', '.join(msg.files_written[:5])}")
        if msg.files_edited:
            parts.append(f"Files edited: {', '.join(msg.files_edited[:5])}")

        return " | ".join(parts)

    def _to_memory(self, extracted: ExtractedMemory, session: ParsedSession) -> Memory:
        """Convert an ExtractedMemory to a storable Memory model."""
        return Memory(
            id=str(uuid.uuid4()),
            session_id=session.session_id,
            project_path=session.project_path,
            category=extracted.category,
            content=extracted.content,
            context=extracted.context,
            importance=extracted.importance,
            file_paths=extracted.file_paths,
        )

    @staticmethod
    def _split_into_paragraphs(text: str) -> list[str]:
        """Split text into paragraphs for individual analysis."""
        # Split on double newlines or major section breaks
        raw = re.split(r"\n{2,}", text)
        return [p.strip() for p in raw if p.strip()]

    @staticmethod
    def _truncate(text: str, max_length: int) -> str:
        """Truncate text to max_length, breaking at word boundary."""
        if len(text) <= max_length:
            return text
        truncated = text[:max_length]
        # Break at last space
        last_space = truncated.rfind(" ")
        if last_space > max_length // 2:
            truncated = truncated[:last_space]
        return truncated + "..."
