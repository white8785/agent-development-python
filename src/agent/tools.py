"""Built-in tools for the agent: filesystem and shell operations.

Each tool is a ``Tool`` instance with a JSON Schema for parameter validation
and an async ``execute`` function.  Tools return plain strings -- the agent
loop wraps them into ``ToolResultMessage`` objects.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from agent.types import Mode, Tool

logger = logging.getLogger(__name__)

COMMAND_TIMEOUT_SECONDS = 120


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------


async def _read_file(path: str) -> str:
    """Read and return the contents of a file."""
    target = Path(path).expanduser().resolve()
    return target.read_text(encoding="utf-8")


read_file_tool = Tool(
    name="read_file",
    description="Read the contents of a file at the given path. Returns the full text content.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file to read.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    execute=_read_file,
    read_only=True,
)


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------


async def _write_file(path: str, content: str) -> str:
    """Write content to a file, creating parent directories as needed."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} bytes to {target}"


write_file_tool = Tool(
    name="write_file",
    description=(
        "Write content to a file at the given path. "
        "Creates parent directories if they do not exist. "
        "Overwrites the file if it already exists."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file to write.",
            },
            "content": {
                "type": "string",
                "description": "The content to write to the file.",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
    execute=_write_file,
)


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------


async def _run_command(command: str, timeout: int = COMMAND_TIMEOUT_SECONDS) -> str:
    """Execute a shell command and return combined stdout/stderr."""
    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return f"Command timed out after {timeout} seconds"

    output = stdout.decode("utf-8", errors="replace") if stdout else ""
    if proc.returncode != 0:
        output += f"\n\nCommand exited with code {proc.returncode}"
    return output


run_command_tool = Tool(
    name="run_command",
    description=(
        "Execute a shell command and return the combined stdout and stderr. "
        "An optional timeout in seconds can be provided (default 120s)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default 120).",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    execute=_run_command,
)


# ---------------------------------------------------------------------------
# list_files
# ---------------------------------------------------------------------------


async def _list_files(directory: str = ".", pattern: str = "*") -> str:
    """List files matching a glob pattern in a directory."""
    target = Path(directory).expanduser().resolve()
    if not target.is_dir():
        return f"Error: '{target}' is not a directory"

    matches = sorted(target.glob(pattern))
    if not matches:
        return f"No files matching '{pattern}' in {target}"

    lines = [str(p) for p in matches]
    return "\n".join(lines)


list_files_tool = Tool(
    name="list_files",
    description=(
        "List files in a directory matching an optional glob pattern. "
        "Returns one file path per line."
    ),
    parameters={
        "type": "object",
        "properties": {
            "directory": {
                "type": "string",
                "description": "Directory to search in (default: current directory).",
            },
            "pattern": {
                "type": "string",
                "description": "Glob pattern to match (default: '*').",
            },
        },
        "additionalProperties": False,
    },
    execute=_list_files,
    read_only=True,
)


# ---------------------------------------------------------------------------
# Public list of all built-in tools
# ---------------------------------------------------------------------------

builtin_tools: list[Tool] = [
    read_file_tool,
    write_file_tool,
    run_command_tool,
    list_files_tool,
]


def get_tools_for_mode(mode: Mode) -> list[Tool]:
    """Return the subset of builtin_tools available for the given mode."""
    if mode == Mode.AGENT:
        return list(builtin_tools)
    return [t for t in builtin_tools if t.read_only]
