"""LLM streaming via the OpenAI SDK pointed at a LiteLLM proxy.

Converts the OpenAI streaming response format into our AssistantMessageEvent
types so the rest of the agent can remain provider-agnostic.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from agent.types import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamError,
    StreamStart,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamToolCallEnd,
    StreamToolCallStart,
    TextContent,
    ToolCall,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://llm.poolpartylabs.com/v1"
DEFAULT_MODEL = "sonnet"


def _get_env(name: str, default: str) -> str:
    return os.environ.get(name, default)


async def stream_completion(
    model: str,
    context: Context,
    api_key: str,
    base_url: str,
) -> AsyncIterator[AssistantMessageEvent]:
    """Stream a chat completion from the LLM and yield our event types.

    This function translates the OpenAI streaming protocol into a flat sequence
    of ``AssistantMessageEvent`` objects that the agent loop can consume without
    knowing anything about the underlying provider.
    """
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    # Build the messages payload in OpenAI format
    messages = _build_messages(context)
    tools = _build_tools(context) if context.tools else None

    # The partial AssistantMessage we accumulate during streaming
    assistant_msg = AssistantMessage(model=model)

    try:
        create_kwargs: dict = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            create_kwargs["tools"] = tools

        response = await client.chat.completions.create(**create_kwargs)

        yield StreamStart()

        # Track in-progress tool calls by index
        tool_call_builders: dict[int, _ToolCallBuilder] = {}
        current_text = ""

        async for chunk in response:
            choice = chunk.choices[0] if chunk.choices else None
            if choice is None:
                continue

            delta = choice.delta

            # Handle finish reason
            if choice.finish_reason:
                assistant_msg.stop_reason = _map_stop_reason(choice.finish_reason)

            # --- Text content ---
            if delta.content:
                current_text += delta.content
                yield StreamTextDelta(delta=delta.content)

            # --- Tool calls ---
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_call_builders:
                        builder = _ToolCallBuilder(
                            call_id=tc_delta.id or "",
                            name=(
                                tc_delta.function.name
                                if tc_delta.function and tc_delta.function.name
                                else ""
                            ),
                        )
                        tool_call_builders[idx] = builder
                        yield StreamToolCallStart(
                            tool_call_id=builder.id,
                            tool_name=builder.name,
                        )

                    builder = tool_call_builders[idx]
                    if tc_delta.id:
                        builder.id = tc_delta.id
                    if tc_delta.function and tc_delta.function.name:
                        builder.name = tc_delta.function.name
                    if tc_delta.function and tc_delta.function.arguments:
                        builder.arguments_json += tc_delta.function.arguments
                        yield StreamToolCallDelta(delta=tc_delta.function.arguments)

        # Finalize text content
        if current_text:
            assistant_msg.content.append(TextContent(text=current_text))

        # Finalize tool calls
        for builder in tool_call_builders.values():
            tool_call = builder.build()
            assistant_msg.content.append(tool_call)
            yield StreamToolCallEnd(tool_call=tool_call)

        if assistant_msg.content and any(isinstance(c, ToolCall) for c in assistant_msg.content):
            assistant_msg.stop_reason = "tool_use"

        yield StreamDone(message=assistant_msg)

    except Exception as exc:
        logger.exception("Stream error")
        assistant_msg.stop_reason = "error"
        assistant_msg.error_message = str(exc)
        yield StreamError(message=assistant_msg)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


class _ToolCallBuilder:
    """Accumulates streamed tool call deltas into a complete ToolCall."""

    __slots__ = ("arguments_json", "id", "name")

    def __init__(self, call_id: str, name: str) -> None:
        self.id = call_id
        self.name = name
        self.arguments_json = ""

    def build(self) -> ToolCall:
        try:
            arguments = json.loads(self.arguments_json) if self.arguments_json else {}
        except json.JSONDecodeError:
            arguments = {}
        return ToolCall(id=self.id, name=self.name, arguments=arguments)


def _map_stop_reason(reason: str) -> str:
    match reason:
        case "stop":
            return "stop"
        case "length":
            return "length"
        case "tool_calls" | "function_call":
            return "tool_use"
        case _:
            return "stop"


def _build_messages(context: Context) -> list[dict]:
    """Convert our message types to the OpenAI messages format."""
    result: list[dict] = []

    if context.system_prompt:
        result.append({"role": "system", "content": context.system_prompt})

    for msg in context.messages:
        match msg.role:
            case "user":
                result.append({"role": "user", "content": msg.content})
            case "assistant":
                entry: dict = {"role": "assistant"}
                text_parts = [c.text for c in msg.content if isinstance(c, TextContent)]
                tool_calls_out = []
                for c in msg.content:
                    if isinstance(c, ToolCall):
                        tool_calls_out.append(
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.name,
                                    "arguments": json.dumps(c.arguments),
                                },
                            }
                        )
                if text_parts:
                    entry["content"] = "".join(text_parts)
                else:
                    entry["content"] = None
                if tool_calls_out:
                    entry["tool_calls"] = tool_calls_out
                result.append(entry)
            case "tool_result":
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "content": msg.content,
                    }
                )

    return result


def _build_tools(context: Context) -> list[dict]:
    """Convert our Tool definitions to OpenAI function tool format."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in context.tools
    ]
