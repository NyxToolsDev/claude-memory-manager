"""Tests for the JSONL and diff parsers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_memory.parsers.diff_parser import DiffParser, FileDiff
from claude_memory.parsers.jsonl_parser import JsonlParser, ParsedSession


class TestJsonlParser:
    """Test the JSONL session log parser."""

    def setup_method(self) -> None:
        self.parser = JsonlParser()

    def test_parse_file(self, sample_jsonl_file: Path) -> None:
        """Parsing a JSONL file produces a valid session."""
        result = self.parser.parse_file(sample_jsonl_file)

        assert result is not None
        assert isinstance(result, ParsedSession)
        assert result.session_id == "test-session-001"
        assert len(result.messages) >= 2

    def test_parse_file_extracts_roles(self, sample_jsonl_file: Path) -> None:
        """Parser correctly identifies human and assistant roles."""
        result = self.parser.parse_file(sample_jsonl_file)
        assert result is not None

        roles = [m.role for m in result.messages]
        assert "human" in roles
        assert "assistant" in roles

    def test_parse_file_extracts_timestamps(self, sample_jsonl_file: Path) -> None:
        """Parser extracts timestamps from messages."""
        result = self.parser.parse_file(sample_jsonl_file)
        assert result is not None
        assert result.started_at is not None
        assert result.ended_at is not None

    def test_parse_file_extracts_tool_calls(self, sample_jsonl_file: Path) -> None:
        """Parser identifies tool calls in assistant messages."""
        result = self.parser.parse_file(sample_jsonl_file)
        assert result is not None

        # The sample has a Write tool call
        assistant_msgs = result.assistant_messages
        tool_msgs = [m for m in assistant_msgs if m.tool_calls]
        assert len(tool_msgs) >= 1

    def test_parse_file_extracts_file_ops(self, sample_jsonl_file: Path) -> None:
        """Parser extracts file write/edit operations."""
        result = self.parser.parse_file(sample_jsonl_file)
        assert result is not None

        # Should have at least one file written
        all_written = []
        for msg in result.messages:
            all_written.extend(msg.files_written)

        assert len(all_written) >= 1
        assert "src/components/UserProfile.tsx" in all_written

    def test_parse_missing_file(self, tmp_dir: Path) -> None:
        """Parsing a nonexistent file returns None."""
        result = self.parser.parse_file(tmp_dir / "nonexistent.jsonl")
        assert result is None

    def test_parse_malformed_json(self, tmp_dir: Path) -> None:
        """Parser skips malformed JSON lines gracefully."""
        log_path = tmp_dir / "bad.jsonl"
        with open(log_path, "w") as f:
            f.write('{"role": "human", "content": "hello"}\n')
            f.write("this is not valid json\n")
            f.write('{"role": "assistant", "content": "world"}\n')

        result = self.parser.parse_file(log_path)
        assert result is not None
        assert len(result.messages) == 2

    def test_parse_empty_file(self, tmp_dir: Path) -> None:
        """Parsing an empty file returns a session with no messages."""
        log_path = tmp_dir / "empty.jsonl"
        log_path.write_text("")

        result = self.parser.parse_file(log_path)
        assert result is not None
        assert len(result.messages) == 0

    def test_discover_sessions(self, tmp_dir: Path) -> None:
        """discover_sessions finds JSONL files in the expected structure."""
        # Create the standard directory structure
        sessions_dir = tmp_dir / "project-hash" / "sessions"
        sessions_dir.mkdir(parents=True)
        (sessions_dir / "session1.jsonl").write_text('{"role":"human","content":"hi"}\n')
        (sessions_dir / "session2.jsonl").write_text('{"role":"human","content":"hello"}\n')

        found = self.parser.discover_sessions(tmp_dir)
        assert len(found) == 2
        assert all(f.suffix == ".jsonl" for f in found)

    def test_discover_sessions_empty_dir(self, tmp_dir: Path) -> None:
        """discover_sessions returns empty list for empty directory."""
        empty = tmp_dir / "empty_discovery"
        empty.mkdir()
        found = self.parser.discover_sessions(empty)
        assert found == []

    def test_conversation_text_property(self, sample_jsonl_file: Path) -> None:
        """conversation_text concatenates all messages."""
        result = self.parser.parse_file(sample_jsonl_file)
        assert result is not None

        text = result.conversation_text
        assert "[Human]" in text
        assert "[Assistant]" in text
        assert len(text) > 0

    def test_content_as_list_of_blocks(self, tmp_dir: Path) -> None:
        """Parser handles content as a list of content blocks."""
        log_path = tmp_dir / "blocks.jsonl"
        entry = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Here is my analysis."},
                {"type": "tool_use", "name": "Read", "input": {"file_path": "test.py"}},
            ],
        }
        log_path.write_text(json.dumps(entry) + "\n")

        result = self.parser.parse_file(log_path)
        assert result is not None
        assert len(result.messages) == 1
        assert "analysis" in result.messages[0].content
        assert "[Tool: Read]" in result.messages[0].content


class TestDiffParser:
    """Test the unified diff parser."""

    def setup_method(self) -> None:
        self.parser = DiffParser()

    def test_parse_simple_diff(self) -> None:
        """Parse a simple unified diff."""
        diff_text = """diff --git a/src/app.ts b/src/app.ts
index 1234567..abcdefg 100644
--- a/src/app.ts
+++ b/src/app.ts
@@ -10,3 +10,4 @@ import express from 'express';
 const app = express();
+app.use(cors());
 app.use(express.json());
"""
        diffs = self.parser.parse(diff_text)
        assert len(diffs) == 1
        assert diffs[0].file_path == "src/app.ts"
        assert diffs[0].total_additions == 1

    def test_parse_new_file(self) -> None:
        """Parse a diff for a new file."""
        diff_text = """diff --git a/src/new.ts b/src/new.ts
new file mode 100644
--- /dev/null
+++ b/src/new.ts
@@ -0,0 +1,3 @@
+export function hello() {
+  return "world";
+}
"""
        diffs = self.parser.parse(diff_text)
        assert len(diffs) == 1
        assert diffs[0].is_new_file is True
        assert diffs[0].total_additions == 3

    def test_parse_deleted_file(self) -> None:
        """Parse a diff for a deleted file."""
        diff_text = """diff --git a/old.ts b/old.ts
deleted file mode 100644
--- a/old.ts
+++ /dev/null
@@ -1,2 +0,0 @@
-export const x = 1;
-export const y = 2;
"""
        diffs = self.parser.parse(diff_text)
        assert len(diffs) == 1
        assert diffs[0].is_deleted is True
        assert diffs[0].total_deletions == 2

    def test_parse_multiple_files(self) -> None:
        """Parse a diff with multiple files."""
        diff_text = """diff --git a/a.ts b/a.ts
--- a/a.ts
+++ b/a.ts
@@ -1,1 +1,2 @@
 line1
+line2
diff --git a/b.ts b/b.ts
--- a/b.ts
+++ b/b.ts
@@ -1,1 +1,2 @@
 line1
+line2
"""
        diffs = self.parser.parse(diff_text)
        assert len(diffs) == 2

    def test_parse_empty_diff(self) -> None:
        """Parsing empty text returns no diffs."""
        assert self.parser.parse("") == []
        assert self.parser.parse("   ") == []

    def test_language_detection(self) -> None:
        """DiffParser detects programming language from file extension."""
        diff_text = """diff --git a/main.py b/main.py
--- a/main.py
+++ b/main.py
@@ -1,1 +1,2 @@
 import os
+import sys
"""
        diffs = self.parser.parse(diff_text)
        assert len(diffs) == 1
        assert diffs[0].language == "python"

    def test_parse_edit_operations(self) -> None:
        """parse_edit_operations creates a FileDiff from before/after content."""
        diff = self.parser.parse_edit_operations(
            file_path="src/utils.ts",
            old_content="const x = 1;\nconst y = 2;\n",
            new_content="const x = 1;\nconst y = 3;\nconst z = 4;\n",
        )

        assert diff.file_path == "src/utils.ts"
        assert diff.language == "typescript"
        assert diff.total_additions >= 1

    def test_change_summary_property(self) -> None:
        """FileDiff.change_summary produces readable text."""
        diff = FileDiff(file_path="test.py", is_new_file=True)
        assert "New file" in diff.change_summary

        diff2 = FileDiff(file_path="old.py", is_deleted=True)
        assert "Deleted" in diff2.change_summary
