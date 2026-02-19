"""The agent loop: stream LLM responses, execute tools, repeat.

The loop is an async generator that yields ``AgentEvent`` objects for UI
consumption.  It follows the pi-mono pattern of turn-based iteration:

    1. Send context to the LLM and stream the response.
    2. If the response contains tool calls, execute them sequentially.
    3. Add tool results to the context and go back to step 1.
    4. When the LLM stops without tool calls, the loop ends.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

import jsonschema

from agent.types import (
    AgentEnd,
    AgentEvent,
    AgentStart,
    AssistantMessage,
    Context,
    MessageDelta,
    MessageEnd,
    MessageStart,
    Mode,
    StreamDone,
    StreamError,
    StreamFn,
    StreamTextDelta,
    StreamToolCallEnd,
    Tool,
    ToolCall,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolResultMessage,
    TurnEnd,
    TurnStart,
)

logger = logging.getLogger(__name__)


async def agent_loop(
    prompt: str,
    context: Context,
    stream_fn: StreamFn,
    *,
    model: str,
    api_key: str,
    base_url: str,
    mode: Mode = Mode.AGENT,
) -> AsyncIterator[AgentEvent]:
    """Run the agent loop until the LLM stops or an error occurs.

    Yields a flat stream of ``AgentEvent`` objects so that callers (CLI, TUI,
    tests) can react to each lifecycle phase without coupling to the loop
    internals.

    The ``mode`` parameter provides defense-in-depth: even if the tool list
    was correctly filtered, the loop itself rejects non-read-only tools when
    running in ``ask`` mode.
    """
    from agent.types import UserMessage

    # Add the user prompt to the context
    user_msg = UserMessage(content=prompt)
    context.messages.append(user_msg)
    new_messages: list = [user_msg]

    yield AgentStart()
    yield MessageStart(message=user_msg)
    yield MessageEnd(message=user_msg)

    has_tool_calls = True

    while has_tool_calls:
        yield TurnStart()

        # Stream the LLM response
        assistant_msg = AssistantMessage(model=model)
        tool_calls: list[ToolCall] = []

        async for event in stream_fn(model, context, api_key, base_url):
            match event:
                case StreamTextDelta(delta=delta):
                    yield MessageDelta(delta=delta)
                case StreamToolCallEnd(tool_call=tc):
                    tool_calls.append(tc)
                case StreamDone(message=msg):
                    assistant_msg = msg
                case StreamError(message=msg):
                    assistant_msg = msg

        # Add assistant message to context
        context.messages.append(assistant_msg)
        new_messages.append(assistant_msg)

        yield MessageStart(message=assistant_msg)
        yield MessageEnd(message=assistant_msg)

        # Check for errors
        if assistant_msg.stop_reason == "error":
            yield TurnEnd(assistant_message=assistant_msg, tool_results=[])
            break

        # Execute tool calls if any
        has_tool_calls = len(tool_calls) > 0
        tool_results: list[ToolResultMessage] = []

        if has_tool_calls:
            for tc in tool_calls:
                result = await _execute_tool_call(tc, context.tools, mode=mode)
                tool_results.append(result)

                yield ToolExecutionStart(
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                )
                yield ToolExecutionEnd(
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    result=result.content,
                    is_error=result.is_error,
                )

                # Add to context for the next LLM turn
                context.messages.append(result)
                new_messages.append(result)

        yield TurnEnd(assistant_message=assistant_msg, tool_results=tool_results)

    yield AgentEnd(messages=new_messages)


async def _execute_tool_call(
    tool_call: ToolCall,
    tools: list[Tool],
    *,
    mode: Mode = Mode.AGENT,
) -> ToolResultMessage:
    """Find and execute a tool, returning a ToolResultMessage.

    Handles four failure modes:
    - Tool not allowed in current mode (defense-in-depth)
    - Tool not found
    - Argument validation failure
    - Execution exception
    """
    tool = _find_tool(tool_call.name, tools)
    if tool is None:
        return ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=f"Error: tool '{tool_call.name}' not found",
            is_error=True,
        )

    # Defense-in-depth: reject non-read-only tools in ask mode
    if mode == Mode.ASK and not tool.read_only:
        return ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=f"Error: tool '{tool_call.name}' is not available in ask mode",
            is_error=True,
        )

    # Validate arguments against JSON Schema
    validation_error = _validate_arguments(tool_call.arguments, tool.parameters)
    if validation_error is not None:
        return ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=f"Error: invalid arguments: {validation_error}",
            is_error=True,
        )

    try:
        result = await tool.execute(**tool_call.arguments)
        return ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=result,
        )
    except Exception as exc:
        logger.exception("Tool execution failed: %s", tool_call.name)
        return ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=f"Error: {exc}",
            is_error=True,
        )


def _find_tool(name: str, tools: list[Tool]) -> Tool | None:
    """Look up a tool by name."""
    for tool in tools:
        if tool.name == name:
            return tool
    return None


def _validate_arguments(arguments: dict, schema: dict) -> str | None:
    """Validate tool arguments against a JSON Schema.

    Returns ``None`` if valid, or an error string if invalid.
    """
    try:
        jsonschema.validate(instance=arguments, schema=schema)
    except jsonschema.ValidationError as exc:
        return exc.message
    return None
