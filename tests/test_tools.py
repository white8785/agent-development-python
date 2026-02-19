"""Tests for agent.tools -- built-in tool implementations."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from agent.tools import (
    builtin_tools,
    list_files_tool,
    read_file_tool,
    run_command_tool,
    write_file_tool,
)


class TestReadFileTool(unittest.TestCase):
    def test_read_existing_file(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("hello world")
            path = f.name
        try:
            result = asyncio.run(read_file_tool.execute(path=path))
            self.assertEqual(result, "hello world")
        finally:
            Path(path).unlink()

    def test_read_nonexistent_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            asyncio.run(read_file_tool.execute(path="/tmp/nonexistent_agent_test_file.txt"))

    def test_tool_metadata(self) -> None:
        self.assertEqual(read_file_tool.name, "read_file")
        self.assertIn("path", read_file_tool.parameters["properties"])
        self.assertIn("path", read_file_tool.parameters["required"])


class TestWriteFileTool(unittest.TestCase):
    def test_write_new_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "output.txt")
            result = asyncio.run(write_file_tool.execute(path=path, content="data"))
            self.assertIn("Wrote", result)
            self.assertEqual(Path(path).read_text(), "data")

    def test_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "sub" / "dir" / "file.txt")
            asyncio.run(write_file_tool.execute(path=path, content="nested"))
            self.assertEqual(Path(path).read_text(), "nested")

    def test_overwrites_existing_file(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("old")
            path = f.name
        try:
            asyncio.run(write_file_tool.execute(path=path, content="new"))
            self.assertEqual(Path(path).read_text(), "new")
        finally:
            Path(path).unlink()


class TestRunCommandTool(unittest.TestCase):
    def test_simple_command(self) -> None:
        result = asyncio.run(run_command_tool.execute(command="echo hello"))
        self.assertIn("hello", result)

    def test_command_with_nonzero_exit(self) -> None:
        result = asyncio.run(run_command_tool.execute(command="exit 1"))
        self.assertIn("exited with code 1", result)

    def test_command_timeout(self) -> None:
        result = asyncio.run(run_command_tool.execute(command="sleep 10", timeout=1))
        self.assertIn("timed out", result)


class TestListFilesTool(unittest.TestCase):
    def test_list_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "a.txt").touch()
            (Path(tmpdir) / "b.py").touch()
            result = asyncio.run(list_files_tool.execute(directory=tmpdir))
            self.assertIn("a.txt", result)
            self.assertIn("b.py", result)

    def test_list_with_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "a.txt").touch()
            (Path(tmpdir) / "b.py").touch()
            result = asyncio.run(list_files_tool.execute(directory=tmpdir, pattern="*.py"))
            self.assertNotIn("a.txt", result)
            self.assertIn("b.py", result)

    def test_list_nonexistent_directory(self) -> None:
        result = asyncio.run(list_files_tool.execute(directory="/tmp/nonexistent_dir_xyz"))
        self.assertIn("not a directory", result)

    def test_no_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = asyncio.run(list_files_tool.execute(directory=tmpdir, pattern="*.nope"))
            self.assertIn("No files matching", result)


class TestBuiltinToolsList(unittest.TestCase):
    def test_all_tools_present(self) -> None:
        names = {t.name for t in builtin_tools}
        self.assertEqual(names, {"read_file", "write_file", "run_command", "list_files"})

    def test_all_tools_have_schemas(self) -> None:
        for tool in builtin_tools:
            self.assertIn("type", tool.parameters)
            self.assertEqual(tool.parameters["type"], "object")


if __name__ == "__main__":
    unittest.main()
