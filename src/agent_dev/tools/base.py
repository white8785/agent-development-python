"""Base tool protocol and utilities for agent tools.

Defines the Tool protocol that all tools must implement and provides
schema conversion utilities for OpenAI function calling format.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolResult:
    """Result of a tool execution.

    Attributes:
        output: The text output from the tool
        is_error: Whether the execution resulted in an error
    """

    output: str
    is_error: bool = False


class Tool(Protocol):
    """Protocol that all agent tools must implement.

    Tools provide capabilities to the agent like reading files, executing
    shell commands, etc. Each tool has a name, description, and parameter
    schema defined via Pydantic models.
    """

    name: str
    description: str
    label: str
    parameters: type[BaseModel]

    async def execute(
        self,
        tool_call_id: str,
        params: BaseModel,
    ) -> AsyncIterator[str]:
        """Execute the tool with the given parameters.

        Args:
            tool_call_id: Unique identifier for this tool call
            params: Validated parameters for the tool

        Yields:
            Incremental output from the tool execution

        The final yielded value should be the complete output. If an error
        occurs, raise an exception which will be caught and converted to
        an error result.
        """
        ...


def tool_to_openai_schema(tool: Tool) -> dict[str, Any]:
    """Convert a tool to OpenAI function calling schema format.

    Args:
        tool: The tool to convert

    Returns:
        OpenAI function schema dict with type, function.name, function.description,
        and function.parameters
    """
    # Get Pydantic JSON schema
    pydantic_schema = tool.parameters.model_json_schema()

    # Remove definitions section and $defs if present (OpenAI doesn't need them)
    parameters = {
        "type": "object",
        "properties": pydantic_schema.get("properties", {}),
        "required": pydantic_schema.get("required", []),
    }

    # Add property descriptions from schema
    if "properties" in pydantic_schema:
        for prop_name, prop_schema in pydantic_schema["properties"].items():
            if "description" in prop_schema:
                parameters["properties"][prop_name] = prop_schema

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        },
    }
