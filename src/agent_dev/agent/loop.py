"""Core agent loop implementation.

This module contains the main agent loop logic that orchestrates LLM interactions
and tool executions.
"""

import asyncio
import json
from typing import Any

from agent_dev.agent.stream import EventStream
from agent_dev.agent.types import (
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    AssistantMessage,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    TextContent,
    ToolCall,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    ToolResultMessage,
    TurnEndEvent,
    TurnStartEvent,
    UserMessage,
)
from agent_dev.config import Config
from agent_dev.llm.client import LLMClient
from agent_dev.tools.base import Tool


def _convert_to_openai_format(messages: list[AgentMessage]) -> list[dict[str, Any]]:
    """Convert agent messages to OpenAI API format.

    Filters messages to only include user, assistant, and tool_result roles.

    Args:
        messages: Agent messages to convert

    Returns:
        List of messages in OpenAI format
    """
    result = []

    for msg in messages:
        if isinstance(msg, UserMessage):
            result.append({"role": "user", "content": msg.content})

        elif isinstance(msg, AssistantMessage):
            # Build content array
            content_parts = []
            tool_calls_data = []

            for block in msg.content:
                if block.type == "text":
                    content_parts.append({"type": "text", "text": block.text})
                elif block.type == "tool_call":
                    tool_calls_data.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": block.arguments,
                            },
                        }
                    )

            # Build assistant message
            openai_msg: dict[str, Any] = {"role": "assistant"}

            # Add content if present
            if content_parts:
                if len(content_parts) == 1 and content_parts[0]["type"] == "text":
                    openai_msg["content"] = content_parts[0]["text"]
                else:
                    openai_msg["content"] = content_parts

            # Add tool calls if present
            if tool_calls_data:
                openai_msg["tool_calls"] = tool_calls_data

            result.append(openai_msg)

        elif isinstance(msg, ToolResultMessage):
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.text_content(),
                }
            )

    return result


async def _execute_tool(
    tool: Tool,
    tool_call: ToolCall,
    stream: EventStream[AgentEvent, list[AgentMessage]],
) -> ToolResultMessage:
    """Execute a single tool and yield events.

    Args:
        tool: The tool to execute
        tool_call: The tool call to execute
        stream: Event stream to push events to

    Returns:
        Tool result message
    """
    # Emit execution start
    stream.push(
        ToolExecutionStartEvent(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
        )
    )

    # Parse arguments
    try:
        params_dict = json.loads(tool_call.arguments)
        params = tool.parameters.model_validate(params_dict)
    except (json.JSONDecodeError, ValueError) as err:
        # Invalid arguments
        result_msg = ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=[TextContent(text=f"Invalid arguments: {err}")],
            is_error=True,
        )
        stream.push(
            ToolExecutionEndEvent(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                result=result_msg,
            )
        )
        return result_msg

    # Execute tool
    try:
        output_parts = []
        async for output_chunk in tool.execute(tool_call.id, params):
            output_parts.append(output_chunk)
            if output_chunk:  # Only emit if non-empty
                stream.push(
                    ToolExecutionUpdateEvent(
                        tool_call_id=tool_call.id,
                        tool_name=tool_call.name,
                        output_delta=output_chunk,
                    )
                )

        output = "".join(output_parts)
        result_msg = ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=[TextContent(text=output)],
            is_error=False,
        )

    except Exception as err:
        # Tool execution failed
        error_text = f"Tool execution failed: {err}"
        result_msg = ToolResultMessage(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=[TextContent(text=error_text)],
            is_error=True,
        )

    # Emit execution end
    stream.push(
        ToolExecutionEndEvent(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            result=result_msg,
        )
    )

    return result_msg


async def _stream_assistant_turn(
    llm_client: LLMClient,
    messages: list[AgentMessage],
    tools: list[Tool],
    system_prompt: str,
    stream: EventStream[AgentEvent, list[AgentMessage]],
) -> AssistantMessage | None:
    """Stream one assistant turn (LLM response).

    Args:
        llm_client: LLM client for streaming
        messages: Conversation history
        tools: Available tools
        system_prompt: System prompt
        stream: Event stream to push events to

    Returns:
        The final assistant message, or None if error
    """
    # Convert messages to OpenAI format
    openai_messages = _convert_to_openai_format(messages)

    # Emit turn start
    stream.push(TurnStartEvent())

    try:
        # Stream LLM response
        async for event in llm_client.stream_completion(
            messages=openai_messages,
            tools=tools,
            system_prompt=system_prompt,
        ):
            if isinstance(event, MessageStartEvent | MessageUpdateEvent):
                stream.push(event)
            elif isinstance(event, MessageEndEvent):
                stream.push(event)
                # Emit turn end
                stream.push(TurnEndEvent())
                return event.message

    except Exception as err:
        # LLM call failed
        stream.push(TurnEndEvent())
        stream.push(
            AgentEndEvent(
                reason="error",
                error_message=f"LLM call failed: {err}",
            )
        )
        return None

    return None


async def agent_loop(
    user_prompt: str,
    config: Config,
    tools: list[Tool],
    system_prompt: str,
) -> EventStream[AgentEvent, list[AgentMessage]]:
    """Main agent loop for processing a user prompt.

    Args:
        user_prompt: The user's input message
        config: Agent configuration
        tools: Available tools
        system_prompt: System prompt for the LLM

    Returns:
        Event stream that yields agent events
    """
    # Create event stream
    stream: EventStream[AgentEvent, list[AgentMessage]] = EventStream()

    # Create LLM client
    llm_client = LLMClient(config)

    # Start background task
    async def run_loop() -> list[AgentMessage]:
        """Background task that runs the agent loop."""
        # Initialize conversation with user message
        messages: list[AgentMessage] = [UserMessage(content=user_prompt)]

        # Emit start event
        stream.push(AgentStartEvent())

        # Build tools by name for lookup
        tools_by_name = {tool.name: tool for tool in tools}

        # Main loop
        while True:
            # Stream assistant turn
            assistant_msg = await _stream_assistant_turn(
                llm_client=llm_client,
                messages=messages,
                tools=tools,
                system_prompt=system_prompt,
                stream=stream,
            )

            if assistant_msg is None:
                # Error occurred, already emitted AgentEndEvent
                break

            # Add assistant message to history
            messages.append(assistant_msg)

            # Extract tool calls
            tool_calls = assistant_msg.tool_calls()

            if not tool_calls:
                # No tool calls, conversation is complete
                stream.push(AgentEndEvent(reason="complete"))
                break

            # Execute tool calls sequentially
            for tool_call in tool_calls:
                # Find tool
                tool = tools_by_name.get(tool_call.name)

                if tool is None:
                    # Unknown tool
                    result_msg = ToolResultMessage(
                        tool_call_id=tool_call.id,
                        tool_name=tool_call.name,
                        content=[TextContent(text=f"Unknown tool: {tool_call.name}")],
                        is_error=True,
                    )
                else:
                    # Execute tool
                    result_msg = await _execute_tool(tool, tool_call, stream)

                # Add result to messages
                messages.append(result_msg)

        # End stream
        stream.end(messages)
        return messages

    # Start background task
    _task = asyncio.create_task(run_loop())  # noqa: RUF006
    # Note: task is not awaited, it runs in background and pushes to stream

    return stream


async def agent_loop_continue(
    messages: list[AgentMessage],
    config: Config,
    tools: list[Tool],
    system_prompt: str,
) -> EventStream[AgentEvent, list[AgentMessage]]:
    """Continue an agent loop from existing messages.

    Args:
        messages: Existing conversation history
        config: Agent configuration
        tools: Available tools
        system_prompt: System prompt for the LLM

    Returns:
        Event stream that yields agent events
    """
    # Create event stream
    stream: EventStream[AgentEvent, list[AgentMessage]] = EventStream()

    # Create LLM client
    llm_client = LLMClient(config)

    # Start background task
    async def run_loop() -> list[AgentMessage]:
        """Background task that continues the agent loop."""
        # Copy messages to avoid mutation
        current_messages = list(messages)

        # Emit start event
        stream.push(AgentStartEvent())

        # Build tools by name for lookup
        tools_by_name = {tool.name: tool for tool in tools}

        # Main loop (same as agent_loop)
        while True:
            # Stream assistant turn
            assistant_msg = await _stream_assistant_turn(
                llm_client=llm_client,
                messages=current_messages,
                tools=tools,
                system_prompt=system_prompt,
                stream=stream,
            )

            if assistant_msg is None:
                break

            current_messages.append(assistant_msg)

            tool_calls = assistant_msg.tool_calls()

            if not tool_calls:
                stream.push(AgentEndEvent(reason="complete"))
                break

            for tool_call in tool_calls:
                tool = tools_by_name.get(tool_call.name)

                if tool is None:
                    result_msg = ToolResultMessage(
                        tool_call_id=tool_call.id,
                        tool_name=tool_call.name,
                        content=[TextContent(text=f"Unknown tool: {tool_call.name}")],
                        is_error=True,
                    )
                else:
                    result_msg = await _execute_tool(tool, tool_call, stream)

                current_messages.append(result_msg)

        stream.end(current_messages)
        return current_messages

    # Start background task
    _task = asyncio.create_task(run_loop())  # noqa: RUF006
    # Note: task is not awaited, it runs in background and pushes to stream

    return stream
