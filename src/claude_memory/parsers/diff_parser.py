"""Parse code diffs for change context.

Extracts structured information from unified diff format, identifying
what files changed, what kind of changes were made (additions, deletions,
modifications), and providing context for memory extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class HunkChange:
    """A single hunk (contiguous block of changes) within a diff."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str = ""
    additions: list[str] = field(default_factory=list)
    deletions: list[str] = field(default_factory=list)
    context_lines: list[str] = field(default_factory=list)

    @property
    def is_pure_addition(self) -> bool:
        """True if this hunk only adds lines."""
        return len(self.additions) > 0 and len(self.deletions) == 0

    @property
    def is_pure_deletion(self) -> bool:
        """True if this hunk only removes lines."""
        return len(self.deletions) > 0 and len(self.additions) == 0

    @property
    def summary(self) -> str:
        """Short summary of what this hunk does."""
        if self.is_pure_addition:
            return f"+{len(self.additions)} lines added"
        if self.is_pure_deletion:
            return f"-{len(self.deletions)} lines deleted"
        return f"+{len(self.additions)}/-{len(self.deletions)} lines modified"


@dataclass
class FileDiff:
    """Represents all changes to a single file."""

    file_path: str
    old_path: str | None = None
    new_path: str | None = None
    is_new_file: bool = False
    is_deleted: bool = False
    is_renamed: bool = False
    hunks: list[HunkChange] = field(default_factory=list)
    language: str | None = None

    @property
    def total_additions(self) -> int:
        return sum(len(h.additions) for h in self.hunks)

    @property
    def total_deletions(self) -> int:
        return sum(len(h.deletions) for h in self.hunks)

    @property
    def change_summary(self) -> str:
        """Human-readable summary of changes to this file."""
        if self.is_new_file:
            return f"New file: {self.file_path} (+{self.total_additions} lines)"
        if self.is_deleted:
            return f"Deleted: {self.file_path} (-{self.total_deletions} lines)"
        if self.is_renamed:
            return f"Renamed: {self.old_path} -> {self.new_path}"
        return (
            f"Modified: {self.file_path} "
            f"(+{self.total_additions}/-{self.total_deletions})"
        )

    @property
    def added_content(self) -> str:
        """All added lines concatenated."""
        lines: list[str] = []
        for hunk in self.hunks:
            lines.extend(hunk.additions)
        return "\n".join(lines)

    @property
    def removed_content(self) -> str:
        """All removed lines concatenated."""
        lines: list[str] = []
        for hunk in self.hunks:
            lines.extend(hunk.deletions)
        return "\n".join(lines)


# Language detection by file extension
_EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".cs": "csharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".sql": "sql",
    ".sh": "bash",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".md": "markdown",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
}

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


class DiffParser:
    """Parse unified diff format into structured FileDiff objects."""

    def parse(self, diff_text: str) -> list[FileDiff]:
        """Parse a unified diff string into a list of FileDiff objects.

        Supports standard unified diff format as produced by `git diff`.

        Args:
            diff_text: Raw unified diff text.

        Returns:
            List of FileDiff objects, one per changed file.
        """
        if not diff_text.strip():
            return []

        diffs: list[FileDiff] = []
        lines = diff_text.splitlines()
        idx = 0

        while idx < len(lines):
            line = lines[idx]

            # Start of a new file diff
            if line.startswith("diff --git"):
                file_diff, idx = self._parse_file_diff(lines, idx)
                if file_diff is not None:
                    diffs.append(file_diff)
            elif line.startswith("---") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++"):
                # Unified diff without git header
                file_diff, idx = self._parse_plain_diff(lines, idx)
                if file_diff is not None:
                    diffs.append(file_diff)
            else:
                idx += 1

        return diffs

    def parse_edit_operations(
        self,
        file_path: str,
        old_content: str,
        new_content: str,
    ) -> FileDiff:
        """Create a FileDiff from before/after content of a file.

        Useful for processing Claude Code Edit tool operations where
        we have the old and new strings but not a unified diff.

        Args:
            file_path: Path of the edited file.
            old_content: Content before the edit.
            new_content: Content after the edit.

        Returns:
            A FileDiff representing the change.
        """
        diff = FileDiff(
            file_path=file_path,
            language=self._detect_language(file_path),
        )

        old_lines = old_content.splitlines()
        new_lines = new_content.splitlines()

        # Simple diff: identify added and removed lines
        old_set = set(old_lines)
        new_set = set(new_lines)

        additions = [line for line in new_lines if line not in old_set]
        deletions = [line for line in old_lines if line not in new_set]

        if additions or deletions:
            hunk = HunkChange(
                old_start=1,
                old_count=len(old_lines),
                new_start=1,
                new_count=len(new_lines),
                additions=additions,
                deletions=deletions,
            )
            diff.hunks.append(hunk)

        if not old_content.strip():
            diff.is_new_file = True

        return diff

    def _parse_file_diff(
        self, lines: list[str], start_idx: int
    ) -> tuple[FileDiff | None, int]:
        """Parse a single file diff starting from a 'diff --git' line."""
        idx = start_idx
        line = lines[idx]

        # Extract file paths from "diff --git a/path b/path"
        match = re.match(r"diff --git a/(.*?) b/(.*?)$", line)
        if not match:
            return None, idx + 1

        old_path = match.group(1)
        new_path = match.group(2)
        file_path = new_path

        file_diff = FileDiff(
            file_path=file_path,
            old_path=old_path,
            new_path=new_path,
            language=self._detect_language(file_path),
        )

        idx += 1

        # Parse file metadata lines
        while idx < len(lines) and not lines[idx].startswith("@@"):
            meta_line = lines[idx]
            if meta_line.startswith("new file mode"):
                file_diff.is_new_file = True
            elif meta_line.startswith("deleted file mode"):
                file_diff.is_deleted = True
            elif meta_line.startswith("rename from"):
                file_diff.is_renamed = True
            elif meta_line.startswith("diff --git"):
                # Next file started
                break
            idx += 1

        # Parse hunks
        while idx < len(lines) and not lines[idx].startswith("diff --git"):
            if lines[idx].startswith("@@"):
                hunk, idx = self._parse_hunk(lines, idx)
                if hunk is not None:
                    file_diff.hunks.append(hunk)
            else:
                idx += 1

        return file_diff, idx

    def _parse_plain_diff(
        self, lines: list[str], start_idx: int
    ) -> tuple[FileDiff | None, int]:
        """Parse a unified diff without git headers."""
        idx = start_idx
        old_path = lines[idx].removeprefix("--- ").removeprefix("a/")
        idx += 1
        new_path = lines[idx].removeprefix("+++ ").removeprefix("b/")
        idx += 1

        file_path = new_path if new_path != "/dev/null" else old_path
        file_diff = FileDiff(
            file_path=file_path,
            old_path=old_path,
            new_path=new_path,
            is_new_file=(old_path == "/dev/null"),
            is_deleted=(new_path == "/dev/null"),
            language=self._detect_language(file_path),
        )

        while idx < len(lines) and lines[idx].startswith("@@"):
            hunk, idx = self._parse_hunk(lines, idx)
            if hunk is not None:
                file_diff.hunks.append(hunk)

        return file_diff, idx

    def _parse_hunk(
        self, lines: list[str], start_idx: int
    ) -> tuple[HunkChange | None, int]:
        """Parse a single @@ hunk."""
        idx = start_idx
        match = _HUNK_HEADER_RE.match(lines[idx])
        if not match:
            return None, idx + 1

        hunk = HunkChange(
            old_start=int(match.group(1)),
            old_count=int(match.group(2) or "1"),
            new_start=int(match.group(3)),
            new_count=int(match.group(4) or "1"),
            header=match.group(5).strip(),
        )
        idx += 1

        while idx < len(lines):
            line = lines[idx]
            if line.startswith("@@") or line.startswith("diff --git"):
                break
            if line.startswith("+"):
                hunk.additions.append(line[1:])
            elif line.startswith("-"):
                hunk.deletions.append(line[1:])
            elif line.startswith(" "):
                hunk.context_lines.append(line[1:])
            elif line.startswith("\\"):
                pass  # "No newline at end of file"
            else:
                break
            idx += 1

        return hunk, idx

    @staticmethod
    def _detect_language(file_path: str) -> str | None:
        """Detect programming language from file extension."""
        for ext, lang in _EXTENSION_LANGUAGES.items():
            if file_path.endswith(ext):
                return lang
        return None
