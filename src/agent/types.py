"""Core types for the agent system.

Mirrors the pi-mono type design but uses Pydantic models and Python idioms.
Message types use discriminated unions via the ``role`` field. AgentEvent uses
discriminated unions via the ``type`` field.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Operational safety modes
# ---------------------------------------------------------------------------


class Mode(StrEnum):
    """Operational safety mode for the agent.

    ASK is read-only (safe default). AGENT has full tool access.
    """

    ASK = "ask"
    AGENT = "agent"


# ---------------------------------------------------------------------------
# Content blocks
# ---------------------------------------------------------------------------


class TextContent(BaseModel):
    """A block of text content inside a message."""

    type: Literal["text"] = "text"
    text: str


class ToolCall(BaseModel):
    """A tool invocation requested by the assistant."""

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


class UserMessage(BaseModel):
    """A message from the user."""

    role: Literal["user"] = "user"
    content: str
    timestamp: float = Field(default_factory=time.time)


class AssistantMessage(BaseModel):
    """A message produced by the LLM."""

    role: Literal["assistant"] = "assistant"
    content: list[TextContent | ToolCall] = Field(default_factory=list)
    model: str = ""
    stop_reason: Literal["stop", "length", "tool_use", "error"] = "stop"
    error_message: str | None = None
    timestamp: float = Field(default_factory=time.time)


class ToolResultMessage(BaseModel):
    """The result of executing a tool."""

    role: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False
    timestamp: float = Field(default_factory=time.time)


type Message = UserMessage | AssistantMessage | ToolResultMessage


# ---------------------------------------------------------------------------
# Tool definition
# ---------------------------------------------------------------------------


class Tool(BaseModel):
    """A tool the agent can invoke.

    ``parameters`` is a JSON Schema dict describing the function parameters.
    ``execute`` is the async callable that runs the tool.

    Tools marked ``read_only=True`` are available in both ``ask`` and ``agent``
    modes.  Tools with ``read_only=False`` (the default) are only available in
    ``agent`` mode.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    execute: Callable[..., Awaitable[str]] = Field(exclude=True)
    read_only: bool = False

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


class Context(BaseModel):
    """The full context sent to the LLM on each turn."""

    system_prompt: str = ""
    messages: list[Message] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# Assistant message streaming events (from the LLM provider)
# ---------------------------------------------------------------------------


class StreamStart(BaseModel):
    type: Literal["start"] = "start"


class StreamTextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class StreamToolCallStart(BaseModel):
    type: Literal["toolcall_start"] = "toolcall_start"
    tool_call_id: str
    tool_name: str


class StreamToolCallDelta(BaseModel):
    type: Literal["toolcall_delta"] = "toolcall_delta"
    delta: str


class StreamToolCallEnd(BaseModel):
    type: Literal["toolcall_end"] = "toolcall_end"
    tool_call: ToolCall


class StreamDone(BaseModel):
    type: Literal["done"] = "done"
    message: AssistantMessage


class StreamError(BaseModel):
    type: Literal["error"] = "error"
    message: AssistantMessage


type AssistantMessageEvent = (
    StreamStart
    | StreamTextDelta
    | StreamToolCallStart
    | StreamToolCallDelta
    | StreamToolCallEnd
    | StreamDone
    | StreamError
)


# ---------------------------------------------------------------------------
# Agent-level events (emitted by the agent loop for UI consumption)
# ---------------------------------------------------------------------------


class AgentStart(BaseModel):
    type: Literal["agent_start"] = "agent_start"


class AgentEnd(BaseModel):
    type: Literal["agent_end"] = "agent_end"
    messages: list[Message] = Field(default_factory=list)


class TurnStart(BaseModel):
    type: Literal["turn_start"] = "turn_start"


class TurnEnd(BaseModel):
    type: Literal["turn_end"] = "turn_end"
    assistant_message: AssistantMessage
    tool_results: list[ToolResultMessage] = Field(default_factory=list)


class MessageStart(BaseModel):
    type: Literal["message_start"] = "message_start"
    message: Message


class MessageDelta(BaseModel):
    type: Literal["message_delta"] = "message_delta"
    delta: str


class MessageEnd(BaseModel):
    type: Literal["message_end"] = "message_end"
    message: Message


class ToolExecutionStart(BaseModel):
    type: Literal["tool_execution_start"] = "tool_execution_start"
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionEnd(BaseModel):
    type: Literal["tool_execution_end"] = "tool_execution_end"
    tool_call_id: str
    tool_name: str
    result: str
    is_error: bool = False


type AgentEvent = (
    AgentStart
    | AgentEnd
    | TurnStart
    | TurnEnd
    | MessageStart
    | MessageDelta
    | MessageEnd
    | ToolExecutionStart
    | ToolExecutionEnd
)


# ---------------------------------------------------------------------------
# Stream function type alias
# ---------------------------------------------------------------------------

type StreamFn = Callable[
    [str, Context, str, str],
    AsyncIterator[AssistantMessageEvent],
]
