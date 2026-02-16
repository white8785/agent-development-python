"""Write tool for creating and overwriting file contents."""

from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import BaseModel, Field


class WriteParams(BaseModel):
    """Parameters for the Write tool."""

    file_path: str = Field(description="Absolute path to the file to write")
    content: str = Field(description="Content to write to the file")


class WriteTool:
    """Tool for writing file contents.

    Creates or overwrites files with the specified content. Creates parent
    directories as needed.
    """

    name = "write"
    description = (
        "Write content to a file, creating it if it doesn't exist or overwriting "
        "if it does. Parent directories are created automatically."
    )
    label = "Write File"
    parameters = WriteParams

    def __init__(self, cwd: Path) -> None:
        """Initialize the Write tool.

        Args:
            cwd: Working directory for resolving relative paths
        """
        self.cwd = cwd

    async def execute(
        self,
        tool_call_id: str,
        params: BaseModel,
    ) -> AsyncIterator[str]:
        """Execute the Write tool.

        Args:
            tool_call_id: Unique identifier for this tool call
            params: Validated WriteParams

        Yields:
            Success message with file path and byte count

        Raises:
            PermissionError: If the file cannot be written
            OSError: If directory creation fails
        """
        if not isinstance(params, WriteParams):
            msg = f"Invalid params type: {type(params)}"
            raise TypeError(msg)

        file_path = Path(params.file_path)

        # Resolve relative paths against cwd
        if not file_path.is_absolute():
            file_path = self.cwd / file_path

        # Create parent directories
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
        except PermissionError as err:
            raise PermissionError(
                f"Permission denied creating directory: {file_path.parent}"
            ) from err

        # Write file contents
        try:
            file_path.write_text(params.content, encoding="utf-8")
        except PermissionError as err:
            raise PermissionError(f"Permission denied writing file: {file_path}") from err

        byte_count = len(params.content.encode("utf-8"))
        line_count = len(params.content.splitlines())

        result = f"Successfully wrote {byte_count} bytes ({line_count} lines) to {file_path}"
        yield result
