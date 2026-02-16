"""LLM client for streaming completions from LiteLLM proxy."""

from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from agent_dev.agent.types import (
    AssistantMessage,
    ContentBlock,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    StopReason,
    TextContent,
    ToolCall,
    Usage,
)
from agent_dev.config import Config
from agent_dev.tools.base import Tool, tool_to_openai_schema


class LLMClient:
    """Client for streaming completions from the LLM.

    Wraps AsyncOpenAI and handles streaming chunks, tool call accumulation,
    and event conversion.
    """

    def __init__(self, config: Config) -> None:
        """Initialize the LLM client.

        Args:
            config: Application configuration
        """
        self.config = config
        self.client = AsyncOpenAI(
            base_url=config.litellm_url,
            api_key=config.litellm_api_key,
        )

    async def stream_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[Tool],
        system_prompt: str | None = None,
    ) -> AsyncIterator[MessageStartEvent | MessageUpdateEvent | MessageEndEvent]:
        """Stream a completion from the LLM.

        Args:
            messages: Conversation messages in OpenAI format
            tools: Available tools for the agent
            system_prompt: System prompt to prepend

        Yields:
            Events for message streaming (start, update, end)

        Raises:
            Exception: If the API call fails
        """
        # Build messages with system prompt
        api_messages = []
        if system_prompt:
            api_messages.append({"role": "system", "content": system_prompt})
        api_messages.extend(messages)

        # Build tool schemas
        tool_schemas = [tool_to_openai_schema(tool) for tool in tools]

        # Track accumulated state
        content_blocks: list[ContentBlock] = []
        current_text = ""
        tool_calls_by_index: dict[int, dict[str, Any]] = {}
        model_name = self.config.litellm_model
        usage_data = Usage()
        stop_reason: StopReason = "end_turn"

        # Start streaming
        try:
            stream = await self.client.chat.completions.create(
                model=self.config.litellm_model,
                messages=api_messages,
                tools=tool_schemas if tool_schemas else None,  # type: ignore[arg-type]
                stream=True,
            )

            # Yield start event
            yield MessageStartEvent(model=model_name)

            # Process chunks
            async for chunk in stream:
                # Update model name if provided
                if chunk.model:
                    model_name = chunk.model

                # Process choices
                if not chunk.choices:
                    continue

                choice = chunk.choices[0]

                # Check for stop reason
                if choice.finish_reason:
                    if choice.finish_reason == "stop":
                        stop_reason = "end_turn"
                    elif choice.finish_reason == "length":
                        stop_reason = "max_tokens"
                    elif choice.finish_reason == "tool_calls":
                        stop_reason = "tool_use"
                    else:
                        stop_reason = "end_turn"

                # Process delta
                delta = choice.delta

                # Handle text content
                if delta.content:
                    current_text += delta.content
                    yield MessageUpdateEvent(
                        delta_type="text",
                        text=delta.content,
                    )

                # Handle tool calls
                if delta.tool_calls:
                    for tool_call_delta in delta.tool_calls:
                        index = tool_call_delta.index

                        # Initialize tool call if new
                        if index not in tool_calls_by_index:
                            tool_calls_by_index[index] = {
                                "id": tool_call_delta.id or "",
                                "name": "",
                                "arguments": "",
                            }

                            # Yield start event for this tool call
                            if tool_call_delta.id:
                                yield MessageUpdateEvent(
                                    delta_type="tool_call_start",
                                    tool_call_id=tool_call_delta.id,
                                    tool_call_name=tool_call_delta.function.name
                                    if tool_call_delta.function
                                    else None,
                                )

                        tool_call = tool_calls_by_index[index]

                        # Update tool call state
                        if tool_call_delta.id:
                            tool_call["id"] = tool_call_delta.id

                        if tool_call_delta.function:
                            if tool_call_delta.function.name:
                                tool_call["name"] = tool_call_delta.function.name

                            if tool_call_delta.function.arguments:
                                tool_call["arguments"] += tool_call_delta.function.arguments
                                yield MessageUpdateEvent(
                                    delta_type="tool_call_delta",
                                    tool_call_id=tool_call["id"],
                                    tool_call_arguments=tool_call_delta.function.arguments,
                                )

            # Finalize content blocks
            if current_text:
                content_blocks.append(TextContent(text=current_text))

            for tool_call_data in tool_calls_by_index.values():
                content_blocks.append(
                    ToolCall(
                        id=tool_call_data["id"],
                        name=tool_call_data["name"],
                        arguments=tool_call_data["arguments"],
                    )
                )

            # Build final message
            assistant_message = AssistantMessage(
                content=content_blocks,
                model=model_name,
                usage=usage_data,
                stop_reason=stop_reason,
            )

            # Yield end event
            yield MessageEndEvent(message=assistant_message)

        except Exception as err:
            # Re-raise with context
            raise RuntimeError(f"LLM completion failed: {err}") from err
