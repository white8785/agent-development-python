"""Tests for session storage."""

from pathlib import Path

import pytest

from agent_dev.agent.types import (
    AssistantMessage,
    TextContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_dev.session.store import SessionStore


def test_session_store_new_id(tmp_path: Path) -> None:
    """Test generating new session IDs."""
    store = SessionStore(tmp_path)

    id1 = store.new_session_id()
    id2 = store.new_session_id()

    assert id1 != id2
    assert len(id1) > 0


def test_session_store_save_and_load(tmp_path: Path) -> None:
    """Test saving and loading a session."""
    store = SessionStore(tmp_path)
    session_id = store.new_session_id()

    # Create some messages
    messages = [
        UserMessage(content="Hello"),
        AssistantMessage(
            content=[TextContent(text="Hi there")],
            model="test-model",
            usage=Usage(input_tokens=10, output_tokens=20),
            stop_reason="end_turn",
        ),
        UserMessage(content="How are you?"),
    ]

    # Save session
    store.save(session_id, messages, model="test-model")

    # Load session
    metadata, loaded_messages = store.load(session_id)

    assert metadata["session_id"] == session_id
    assert metadata["model"] == "test-model"
    assert metadata["message_count"] == 3

    assert len(loaded_messages) == 3
    assert loaded_messages[0].content == "Hello"
    assert loaded_messages[1].text_content() == "Hi there"
    assert loaded_messages[2].content == "How are you?"


def test_session_store_save_with_tool_calls(tmp_path: Path) -> None:
    """Test saving and loading sessions with tool calls."""
    store = SessionStore(tmp_path)
    session_id = store.new_session_id()

    messages = [
        UserMessage(content="List files"),
        AssistantMessage(
            content=[
                TextContent(text="I'll list the files"),
                ToolCall(
                    id="call_123",
                    name="bash",
                    arguments='{"command": "ls"}',
                ),
            ],
            model="test-model",
            usage=Usage(input_tokens=10, output_tokens=20),
            stop_reason="tool_use",
        ),
        ToolResultMessage(
            tool_call_id="call_123",
            tool_name="bash",
            content=[TextContent(text="file1.txt\nfile2.txt")],
            is_error=False,
        ),
    ]

    # Save and load
    store.save(session_id, messages)
    _metadata, loaded_messages = store.load(session_id)

    assert len(loaded_messages) == 3
    assert isinstance(loaded_messages[1], AssistantMessage)
    assert len(loaded_messages[1].tool_calls()) == 1
    assert loaded_messages[1].tool_calls()[0].name == "bash"


def test_session_store_list_sessions(tmp_path: Path) -> None:
    """Test listing sessions."""
    store = SessionStore(tmp_path)

    # Create multiple sessions
    id1 = store.new_session_id()
    id2 = store.new_session_id()

    store.save(id1, [UserMessage(content="First")])
    store.save(id2, [UserMessage(content="Second")])

    # List sessions
    sessions = store.list_sessions()

    assert len(sessions) == 2
    # Should be sorted by creation time (newest first)
    assert sessions[0][0] in {id1, id2}
    assert sessions[1][0] in {id1, id2}


def test_session_store_latest_session_id(tmp_path: Path) -> None:
    """Test getting latest session ID."""
    store = SessionStore(tmp_path)

    # No sessions
    assert store.latest_session_id() is None

    # Create a session
    session_id = store.new_session_id()
    store.save(session_id, [UserMessage(content="Test")])

    # Latest should be this session
    assert store.latest_session_id() == session_id


def test_session_store_load_nonexistent(tmp_path: Path) -> None:
    """Test loading a nonexistent session."""
    store = SessionStore(tmp_path)

    with pytest.raises(FileNotFoundError):
        store.load("nonexistent-id")


def test_session_store_delete(tmp_path: Path) -> None:
    """Test deleting a session."""
    store = SessionStore(tmp_path)
    session_id = store.new_session_id()

    # Create and save
    store.save(session_id, [UserMessage(content="Test")])

    # Verify it exists
    assert store.latest_session_id() == session_id

    # Delete
    store.delete(session_id)

    # Should be gone
    assert store.latest_session_id() is None
