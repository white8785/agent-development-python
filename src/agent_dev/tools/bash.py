"""Bash tool for executing shell commands."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import BaseModel, Field


class BashParams(BaseModel):
    """Parameters for the Bash tool."""

    command: str = Field(description="Shell command to execute")
    timeout: int | None = Field(
        default=120,
        description="Timeout in seconds (default: 120, max: 600)",
    )


class BashTool:
    """Tool for executing shell commands.

    Executes commands in the working directory with timeout support.
    Captures both stdout and stderr, and can kill the process on timeout.
    """

    name = "bash"
    description = (
        "Execute a shell command in the working directory. "
        "Returns the command output (stdout and stderr combined). "
        "Use timeout parameter to limit execution time."
    )
    label = "Run Shell Command"
    parameters = BashParams

    MAX_OUTPUT_LENGTH = 50000  # Truncate output beyond this
    DEFAULT_TIMEOUT = 120
    MAX_TIMEOUT = 600

    def __init__(self, cwd: Path) -> None:
        """Initialize the Bash tool.

        Args:
            cwd: Working directory for command execution
        """
        self.cwd = cwd

    async def execute(
        self,
        tool_call_id: str,
        params: BaseModel,
    ) -> AsyncIterator[str]:
        """Execute the Bash tool.

        Args:
            tool_call_id: Unique identifier for this tool call
            params: Validated BashParams

        Yields:
            Command output as it is produced

        Raises:
            asyncio.TimeoutError: If the command exceeds the timeout
            RuntimeError: If the command returns a non-zero exit code
        """
        if not isinstance(params, BashParams):
            msg = f"Invalid params type: {type(params)}"
            raise TypeError(msg)

        # Validate and normalize timeout
        timeout = params.timeout or self.DEFAULT_TIMEOUT
        timeout = min(timeout, self.MAX_TIMEOUT)

        # Create process
        try:
            process = await asyncio.create_subprocess_shell(
                params.command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,  # Merge stderr into stdout
                cwd=str(self.cwd),
            )
        except Exception as err:
            raise RuntimeError(f"Failed to start command: {err}") from err

        total_bytes = 0
        output_parts = []

        try:
            # Read output incrementally and yield chunks
            if process.stdout is not None:
                while True:
                    try:
                        chunk = await asyncio.wait_for(process.stdout.read(4096), timeout=timeout)
                        if not chunk:
                            break

                        total_bytes += len(chunk)
                        decoded = chunk.decode("utf-8", errors="replace")
                        output_parts.append(decoded)

                        # Stop reading if output is too large
                        if total_bytes > self.MAX_OUTPUT_LENGTH:
                            truncation_msg = (
                                "\n\n... output truncated (exceeded "
                                f"{self.MAX_OUTPUT_LENGTH} bytes) ..."
                            )
                            output_parts.append(truncation_msg)
                            break
                    except TimeoutError:
                        # Kill the process and its children
                        try:
                            process.kill()
                            await process.wait()
                        except ProcessLookupError:
                            pass

                        output = "".join(output_parts)
                        raise TimeoutError(
                            f"Command timed out after {timeout} seconds:\n{output}"
                        ) from None

            # Wait for process to complete
            await process.wait()

            output = "".join(output_parts)

            # Check exit code
            if process.returncode != 0:
                raise RuntimeError(f"Command exited with code {process.returncode}:\n{output}")

            # Yield the complete output
            yield output

        except (TimeoutError, RuntimeError):
            # Re-raise these errors as-is
            raise
        except Exception as err:
            # Wrap unexpected errors
            raise RuntimeError(f"Command execution failed: {err}") from err
        finally:
            # Ensure process is terminated
            if process.returncode is None:
                try:
                    process.kill()
                    await process.wait()
                except ProcessLookupError:
                    pass
