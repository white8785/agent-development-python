"""Tests for agent types and message serialization."""

from agent_dev.agent.types import (
    AssistantMessage,
    TextContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)


def test_user_message_serialization() -> None:
    """Test UserMessage serialization and deserialization."""
    msg = UserMessage(content="Hello")

    # Serialize
    data = msg.model_dump(mode="json")

    # Deserialize
    restored = UserMessage.model_validate(data)

    assert restored.role == "user"
    assert restored.content == "Hello"
    assert restored.timestamp == msg.timestamp


def test_assistant_message_with_text() -> None:
    """Test AssistantMessage with text content."""
    msg = AssistantMessage(
        content=[TextContent(text="Hello world")],
        model="test-model",
        usage=Usage(input_tokens=10, output_tokens=20),
        stop_reason="end_turn",
    )

    assert msg.text_content() == "Hello world"
    assert len(msg.tool_calls()) == 0

    # Serialize and deserialize
    data = msg.model_dump(mode="json")
    restored = AssistantMessage.model_validate(data)

    assert restored.text_content() == "Hello world"
    assert restored.model == "test-model"
    assert restored.usage.total_tokens == 30


def test_assistant_message_with_tool_calls() -> None:
    """Test AssistantMessage with tool calls."""
    msg = AssistantMessage(
        content=[
            TextContent(text="Let me read that file"),
            ToolCall(
                id="call_123",
                name="read",
                arguments='{"file_path": "/tmp/test.txt"}',
            ),
        ],
        model="test-model",
        usage=Usage(input_tokens=10, output_tokens=20),
        stop_reason="tool_use",
    )

    assert msg.text_content() == "Let me read that file"
    assert len(msg.tool_calls()) == 1
    assert msg.tool_calls()[0].name == "read"


def test_tool_result_message() -> None:
    """Test ToolResultMessage."""
    msg = ToolResultMessage(
        tool_call_id="call_123",
        tool_name="read",
        content=[TextContent(text="File contents here")],
        is_error=False,
    )

    assert msg.text_content() == "File contents here"
    assert not msg.is_error

    # Serialize and deserialize
    data = msg.model_dump(mode="json")
    restored = ToolResultMessage.model_validate(data)

    assert restored.tool_call_id == "call_123"
    assert restored.tool_name == "read"
    assert restored.text_content() == "File contents here"
