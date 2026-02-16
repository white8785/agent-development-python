"""Edit tool for exact string replacement in files."""

from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import BaseModel, Field


class EditParams(BaseModel):
    """Parameters for the Edit tool."""

    file_path: str = Field(description="Absolute path to the file to edit")
    old_string: str = Field(description="Exact string to find and replace")
    new_string: str = Field(description="String to replace with")


class EditTool:
    """Tool for editing files via exact string replacement.

    Finds an exact string in a file and replaces it. Errors if the string
    is not found or appears multiple times (ambiguous).
    """

    name = "edit"
    description = (
        "Edit a file by replacing an exact string with a new string. "
        "The old_string must appear exactly once in the file. "
        "If it appears multiple times, the edit is ambiguous and will fail."
    )
    label = "Edit File"
    parameters = EditParams

    def __init__(self, cwd: Path) -> None:
        """Initialize the Edit tool.

        Args:
            cwd: Working directory for resolving relative paths
        """
        self.cwd = cwd

    async def execute(
        self,
        tool_call_id: str,
        params: BaseModel,
    ) -> AsyncIterator[str]:
        """Execute the Edit tool.

        Args:
            tool_call_id: Unique identifier for this tool call
            params: Validated EditParams

        Yields:
            Success message with replacement details

        Raises:
            FileNotFoundError: If the file does not exist
            ValueError: If old_string is not found or appears multiple times
            PermissionError: If the file cannot be read or written
        """
        if not isinstance(params, EditParams):
            msg = f"Invalid params type: {type(params)}"
            raise TypeError(msg)

        file_path = Path(params.file_path)

        # Resolve relative paths against cwd
        if not file_path.is_absolute():
            file_path = self.cwd / file_path

        # Validate file exists
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.is_dir():
            raise IsADirectoryError(f"Path is a directory: {file_path}")

        # Read file contents
        try:
            original_content = file_path.read_text(encoding="utf-8")
        except PermissionError as err:
            raise PermissionError(f"Permission denied reading: {file_path}") from err

        # Check if old_string exists
        count = original_content.count(params.old_string)

        if count == 0:
            raise ValueError(f"String not found in {file_path}:\n{params.old_string[:100]}")

        if count > 1:
            raise ValueError(
                f"String appears {count} times in {file_path}, edit is ambiguous. "
                f"Please provide a more specific string that appears exactly once."
            )

        # Perform replacement
        new_content = original_content.replace(params.old_string, params.new_string, 1)

        # Write back to file
        try:
            file_path.write_text(new_content, encoding="utf-8")
        except PermissionError as err:
            raise PermissionError(f"Permission denied writing: {file_path}") from err

        # Calculate statistics
        old_lines = params.old_string.count("\n") + 1
        new_lines = params.new_string.count("\n") + 1
        line_delta = new_lines - old_lines

        result = (
            f"Successfully replaced {old_lines} line(s) with {new_lines} line(s) in {file_path}"
        )

        if line_delta != 0:
            result += f" (net change: {line_delta:+d} lines)"

        yield result
