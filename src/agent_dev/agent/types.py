"""Type definitions for agent messages, events, and state.

All models use Pydantic v2 with strict validation and immutability where appropriate.
Discriminated unions use Literal types for type safety.
"""

import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ============================================================================
# Content Types
# ============================================================================


class TextContent(BaseModel):
    """Text content block."""

    model_config = ConfigDict(frozen=True)

    type: Literal["text"] = "text"
    text: str


class ToolCall(BaseModel):
    """Tool call content block."""

    model_config = ConfigDict(frozen=True)

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: str  # JSON string of arguments


type ContentBlock = TextContent | ToolCall


# ============================================================================
# Usage and Stop Reason
# ============================================================================


class Usage(BaseModel):
    """Token usage statistics."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )


type StopReason = Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"]


# ============================================================================
# Messages
# ============================================================================


class UserMessage(BaseModel):
    """User message in the conversation."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user"] = "user"
    content: str
    timestamp: float = Field(default_factory=time.time)


class AssistantMessage(BaseModel):
    """Assistant message in the conversation."""

    model_config = ConfigDict(frozen=True)

    role: Literal["assistant"] = "assistant"
    content: list[ContentBlock]
    model: str
    usage: Usage
    stop_reason: StopReason
    timestamp: float = Field(default_factory=time.time)

    def text_content(self) -> str:
        """Extract all text content as a single string."""
        return "".join(block.text for block in self.content if block.type == "text")

    def tool_calls(self) -> list[ToolCall]:
        """Extract all tool calls."""
        return [block for block in self.content if block.type == "tool_call"]


class ToolResultMessage(BaseModel):
    """Tool result message in the conversation."""

    model_config = ConfigDict(frozen=True)

    role: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    tool_name: str
    content: list[TextContent]
    is_error: bool = False
    timestamp: float = Field(default_factory=time.time)

    def text_content(self) -> str:
        """Extract all text content as a single string."""
        return "".join(block.text for block in self.content)


type AgentMessage = UserMessage | AssistantMessage | ToolResultMessage


# ============================================================================
# Events
# ============================================================================


class AgentStartEvent(BaseModel):
    """Agent loop started."""

    model_config = ConfigDict(frozen=True)

    type: Literal["agent_start"] = "agent_start"
    timestamp: float = Field(default_factory=time.time)


class AgentEndEvent(BaseModel):
    """Agent loop ended."""

    model_config = ConfigDict(frozen=True)

    type: Literal["agent_end"] = "agent_end"
    reason: Literal["complete", "error", "aborted"]
    error_message: str | None = None
    timestamp: float = Field(default_factory=time.time)


class TurnStartEvent(BaseModel):
    """LLM turn started."""

    model_config = ConfigDict(frozen=True)

    type: Literal["turn_start"] = "turn_start"
    timestamp: float = Field(default_factory=time.time)


class TurnEndEvent(BaseModel):
    """LLM turn ended."""

    model_config = ConfigDict(frozen=True)

    type: Literal["turn_end"] = "turn_end"
    timestamp: float = Field(default_factory=time.time)


class MessageStartEvent(BaseModel):
    """Assistant message streaming started."""

    model_config = ConfigDict(frozen=True)

    type: Literal["message_start"] = "message_start"
    model: str
    timestamp: float = Field(default_factory=time.time)


class MessageUpdateEvent(BaseModel):
    """Assistant message streaming update."""

    model_config = ConfigDict(frozen=True)

    type: Literal["message_update"] = "message_update"
    delta_type: Literal["text", "tool_call_start", "tool_call_delta"]
    text: str | None = None
    tool_call_id: str | None = None
    tool_call_name: str | None = None
    tool_call_arguments: str | None = None
    timestamp: float = Field(default_factory=time.time)


class MessageEndEvent(BaseModel):
    """Assistant message streaming ended."""

    model_config = ConfigDict(frozen=True)

    type: Literal["message_end"] = "message_end"
    message: AssistantMessage
    timestamp: float = Field(default_factory=time.time)


class ToolExecutionStartEvent(BaseModel):
    """Tool execution started."""

    model_config = ConfigDict(frozen=True)

    type: Literal["tool_execution_start"] = "tool_execution_start"
    tool_call_id: str
    tool_name: str
    arguments: str
    timestamp: float = Field(default_factory=time.time)


class ToolExecutionUpdateEvent(BaseModel):
    """Tool execution progress update."""

    model_config = ConfigDict(frozen=True)

    type: Literal["tool_execution_update"] = "tool_execution_update"
    tool_call_id: str
    tool_name: str
    output_delta: str
    timestamp: float = Field(default_factory=time.time)


class ToolExecutionEndEvent(BaseModel):
    """Tool execution ended."""

    model_config = ConfigDict(frozen=True)

    type: Literal["tool_execution_end"] = "tool_execution_end"
    tool_call_id: str
    tool_name: str
    result: ToolResultMessage
    timestamp: float = Field(default_factory=time.time)


type AgentEvent = (
    AgentStartEvent
    | AgentEndEvent
    | TurnStartEvent
    | TurnEndEvent
    | MessageStartEvent
    | MessageUpdateEvent
    | MessageEndEvent
    | ToolExecutionStartEvent
    | ToolExecutionUpdateEvent
    | ToolExecutionEndEvent
)


# ============================================================================
# Agent State
# ============================================================================


class AgentState(BaseModel):
    """Agent state tracking."""

    messages: list[AgentMessage] = Field(default_factory=list)
    is_streaming: bool = False
    is_executing_tools: bool = False
    pending_tool_calls: int = 0
    total_usage: Usage = Field(default_factory=Usage)
    current_model: str | None = None

    def add_message(self, message: AgentMessage) -> None:
        """Add a message to the conversation history."""
        self.messages.append(message)

    def accumulate_usage(self, usage: Usage) -> None:
        """Accumulate token usage."""
        self.total_usage = Usage(
            input_tokens=self.total_usage.input_tokens + usage.input_tokens,
            output_tokens=self.total_usage.output_tokens + usage.output_tokens,
            cache_creation_input_tokens=(
                self.total_usage.cache_creation_input_tokens + usage.cache_creation_input_tokens
            ),
            cache_read_input_tokens=(
                self.total_usage.cache_read_input_tokens + usage.cache_read_input_tokens
            ),
        )
