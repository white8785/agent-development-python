"""Read tool for reading file contents with line numbers and pagination."""

from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import BaseModel, Field


class ReadParams(BaseModel):
    """Parameters for the Read tool."""

    file_path: str = Field(description="Absolute path to the file to read")
    offset: int | None = Field(
        default=None,
        description="Line number to start reading from (1-indexed)",
    )
    limit: int | None = Field(
        default=None,
        description="Maximum number of lines to read",
    )


class ReadTool:
    """Tool for reading file contents.

    Reads files with line numbers, supports offset/limit for large files,
    and truncates long lines to prevent overwhelming output.
    """

    name = "read"
    description = (
        "Read the contents of a file. Returns file contents with line numbers. "
        "For large files, use offset and limit parameters to read specific sections."
    )
    label = "Read File"
    parameters = ReadParams

    MAX_LINE_LENGTH = 2000
    DEFAULT_MAX_LINES = 2000

    def __init__(self, cwd: Path) -> None:
        """Initialize the Read tool.

        Args:
            cwd: Working directory for resolving relative paths
        """
        self.cwd = cwd

    async def execute(
        self,
        tool_call_id: str,
        params: BaseModel,
    ) -> AsyncIterator[str]:
        """Execute the Read tool.

        Args:
            tool_call_id: Unique identifier for this tool call
            params: Validated ReadParams

        Yields:
            File contents with line numbers

        Raises:
            FileNotFoundError: If the file does not exist
            PermissionError: If the file cannot be read
            IsADirectoryError: If the path is a directory
        """
        if not isinstance(params, ReadParams):
            msg = f"Invalid params type: {type(params)}"
            raise TypeError(msg)

        file_path = Path(params.file_path)

        # Resolve relative paths against cwd
        if not file_path.is_absolute():
            file_path = self.cwd / file_path

        # Validate file exists and is readable
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.is_dir():
            raise IsADirectoryError(f"Path is a directory: {file_path}")

        # Read file contents
        try:
            content = file_path.read_text(encoding="utf-8")
        except PermissionError as err:
            raise PermissionError(f"Permission denied: {file_path}") from err
        except UnicodeDecodeError as err:
            raise ValueError(f"File is not valid UTF-8: {file_path}") from err

        lines = content.splitlines()

        # Apply offset and limit
        start_line = (params.offset or 1) - 1  # Convert to 0-indexed
        end_line = (
            start_line + params.limit if params.limit else start_line + self.DEFAULT_MAX_LINES
        )

        # Ensure we don't go past the end of the file
        end_line = min(end_line, len(lines))

        # Format output with line numbers
        output_lines = []
        for i in range(start_line, end_line):
            line_num = i + 1
            line_content = lines[i]

            # Truncate long lines
            if len(line_content) > self.MAX_LINE_LENGTH:
                line_content = line_content[: self.MAX_LINE_LENGTH - 20] + " ... [truncated]"

            output_lines.append(f"{line_num:6d}\t{line_content}")

        # Add summary if file was truncated
        if end_line < len(lines):
            output_lines.append(
                f"\n... {len(lines) - end_line} more lines (use offset={end_line + 1} to continue)"
            )

        result = "\n".join(output_lines)
        yield result
