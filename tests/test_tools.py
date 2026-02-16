"""Tests for agent tools."""

from pathlib import Path

import pytest

from agent_dev.tools.edit import EditParams, EditTool
from agent_dev.tools.read import ReadParams, ReadTool
from agent_dev.tools.write import WriteParams, WriteTool


@pytest.mark.asyncio
async def test_write_tool(tmp_path: Path) -> None:
    """Test Write tool."""
    tool = WriteTool(cwd=tmp_path)
    params = WriteParams(
        file_path="test.txt",
        content="Hello, world!",
    )

    # Execute tool
    output_parts = []
    async for chunk in tool.execute("call_1", params):
        output_parts.append(chunk)

    output = "".join(output_parts)

    # Verify output message
    assert "test.txt" in output
    assert "13 bytes" in output

    # Verify file was created
    test_file = tmp_path / "test.txt"
    assert test_file.exists()
    assert test_file.read_text() == "Hello, world!"


@pytest.mark.asyncio
async def test_read_tool(tmp_path: Path) -> None:
    """Test Read tool."""
    # Create a test file
    test_file = tmp_path / "test.txt"
    test_file.write_text("Line 1\nLine 2\nLine 3\n")

    tool = ReadTool(cwd=tmp_path)
    params = ReadParams(file_path="test.txt")

    # Execute tool
    output_parts = []
    async for chunk in tool.execute("call_1", params):
        output_parts.append(chunk)

    output = "".join(output_parts)

    # Verify output has line numbers and content
    assert "1\tLine 1" in output
    assert "2\tLine 2" in output
    assert "3\tLine 3" in output


@pytest.mark.asyncio
async def test_read_tool_with_offset_limit(tmp_path: Path) -> None:
    """Test Read tool with offset and limit."""
    # Create a test file with many lines
    test_file = tmp_path / "test.txt"
    lines = [f"Line {i}" for i in range(1, 11)]
    test_file.write_text("\n".join(lines))

    tool = ReadTool(cwd=tmp_path)
    params = ReadParams(
        file_path="test.txt",
        offset=5,
        limit=3,
    )

    # Execute tool
    output_parts = []
    async for chunk in tool.execute("call_1", params):
        output_parts.append(chunk)

    output = "".join(output_parts)

    # Should have lines 5-7
    assert "5\tLine 5" in output
    assert "6\tLine 6" in output
    assert "7\tLine 7" in output

    # Should not have line 4 or 8
    assert "4\tLine 4" not in output
    assert "8\tLine 8" not in output


@pytest.mark.asyncio
async def test_edit_tool(tmp_path: Path) -> None:
    """Test Edit tool."""
    # Create a test file
    test_file = tmp_path / "test.txt"
    test_file.write_text("Hello, world!\nThis is a test.\n")

    tool = EditTool(cwd=tmp_path)
    params = EditParams(
        file_path="test.txt",
        old_string="world",
        new_string="Python",
    )

    # Execute tool
    output_parts = []
    async for chunk in tool.execute("call_1", params):
        output_parts.append(chunk)

    output = "".join(output_parts)

    # Verify output message
    assert "Successfully replaced" in output

    # Verify file was modified
    assert test_file.read_text() == "Hello, Python!\nThis is a test.\n"


@pytest.mark.asyncio
async def test_edit_tool_string_not_found(tmp_path: Path) -> None:
    """Test Edit tool with string not found."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("Hello, world!\n")

    tool = EditTool(cwd=tmp_path)
    params = EditParams(
        file_path="test.txt",
        old_string="Python",
        new_string="Java",
    )

    # Should raise ValueError
    with pytest.raises(ValueError, match="String not found"):
        async for _chunk in tool.execute("call_1", params):
            pass


@pytest.mark.asyncio
async def test_edit_tool_ambiguous(tmp_path: Path) -> None:
    """Test Edit tool with ambiguous string."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("Hello world\nHello world\n")

    tool = EditTool(cwd=tmp_path)
    params = EditParams(
        file_path="test.txt",
        old_string="Hello",
        new_string="Hi",
    )

    # Should raise ValueError about ambiguity
    with pytest.raises(ValueError, match="appears 2 times"):
        async for _chunk in tool.execute("call_1", params):
            pass
