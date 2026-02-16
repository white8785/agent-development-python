"""Tool factory and exports for agent tools."""

from pathlib import Path

from agent_dev.tools.bash import BashTool
from agent_dev.tools.edit import EditTool
from agent_dev.tools.read import ReadTool
from agent_dev.tools.write import WriteTool

__all__ = [
    "BashTool",
    "EditTool",
    "ReadTool",
    "WriteTool",
    "create_coding_tools",
]


def create_coding_tools(cwd: Path) -> list[ReadTool | WriteTool | EditTool | BashTool]:
    """Create all coding tools for the agent.

    Args:
        cwd: Working directory for tool operations

    Returns:
        List of initialized tools
    """
    return [
        ReadTool(cwd=cwd),
        WriteTool(cwd=cwd),
        EditTool(cwd=cwd),
        BashTool(cwd=cwd),
    ]
