"""Tests for agent.types -- message models, serialization, and discriminated unions."""

from __future__ import annotations

import unittest

from agent.types import (
    AgentEnd,
    AgentStart,
    AssistantMessage,
    Context,
    MessageDelta,
    StreamDone,
    StreamError,
    StreamStart,
    StreamTextDelta,
    StreamToolCallEnd,
    TextContent,
    Tool,
    ToolCall,
    ToolResultMessage,
    TurnEnd,
    TurnStart,
    UserMessage,
)


class TestUserMessage(unittest.TestCase):
    def test_defaults(self) -> None:
        msg = UserMessage(content="hello")
        self.assertEqual(msg.role, "user")
        self.assertEqual(msg.content, "hello")
        self.assertIsInstance(msg.timestamp, float)

    def test_serialization_roundtrip(self) -> None:
        msg = UserMessage(content="test", timestamp=1000.0)
        data = msg.model_dump()
        restored = UserMessage.model_validate(data)
        self.assertEqual(restored.content, "test")
        self.assertEqual(restored.timestamp, 1000.0)


class TestAssistantMessage(unittest.TestCase):
    def test_empty_content(self) -> None:
        msg = AssistantMessage()
        self.assertEqual(msg.role, "assistant")
        self.assertEqual(msg.content, [])
        self.assertEqual(msg.stop_reason, "stop")

    def test_with_text_and_tool_call(self) -> None:
        msg = AssistantMessage(
            content=[
                TextContent(text="I will read the file."),
                ToolCall(id="tc_1", name="read_file", arguments={"path": "/tmp/x"}),
            ],
            model="test-model",
            stop_reason="tool_use",
        )
        self.assertEqual(len(msg.content), 2)
        self.assertIsInstance(msg.content[0], TextContent)
        self.assertIsInstance(msg.content[1], ToolCall)
        self.assertEqual(msg.stop_reason, "tool_use")


class TestToolResultMessage(unittest.TestCase):
    def test_success_result(self) -> None:
        msg = ToolResultMessage(
            tool_call_id="tc_1",
            tool_name="read_file",
            content="file contents here",
        )
        self.assertFalse(msg.is_error)

    def test_error_result(self) -> None:
        msg = ToolResultMessage(
            tool_call_id="tc_1",
            tool_name="read_file",
            content="Error: file not found",
            is_error=True,
        )
        self.assertTrue(msg.is_error)


class TestContext(unittest.TestCase):
    def test_empty_context(self) -> None:
        ctx = Context()
        self.assertEqual(ctx.system_prompt, "")
        self.assertEqual(ctx.messages, [])
        self.assertEqual(ctx.tools, [])

    def test_context_with_messages(self) -> None:
        ctx = Context(
            system_prompt="You are helpful.",
            messages=[UserMessage(content="hi")],
        )
        self.assertEqual(len(ctx.messages), 1)
        self.assertEqual(ctx.messages[0].content, "hi")


class TestToolDefinition(unittest.TestCase):
    def test_tool_creation(self) -> None:
        async def noop() -> str:
            return "ok"

        tool = Tool(
            name="test_tool",
            description="A test tool",
            parameters={"type": "object", "properties": {}},
            execute=noop,
        )
        self.assertEqual(tool.name, "test_tool")


class TestStreamEvents(unittest.TestCase):
    def test_stream_start(self) -> None:
        event = StreamStart()
        self.assertEqual(event.type, "start")

    def test_text_delta(self) -> None:
        event = StreamTextDelta(delta="hello")
        self.assertEqual(event.type, "text_delta")
        self.assertEqual(event.delta, "hello")

    def test_tool_call_end(self) -> None:
        tc = ToolCall(id="tc_1", name="read_file", arguments={"path": "/tmp/x"})
        event = StreamToolCallEnd(tool_call=tc)
        self.assertEqual(event.type, "toolcall_end")
        self.assertEqual(event.tool_call.name, "read_file")

    def test_stream_done(self) -> None:
        msg = AssistantMessage(model="m")
        event = StreamDone(message=msg)
        self.assertEqual(event.type, "done")

    def test_stream_error(self) -> None:
        msg = AssistantMessage(model="m", stop_reason="error", error_message="boom")
        event = StreamError(message=msg)
        self.assertEqual(event.type, "error")
        self.assertEqual(event.message.error_message, "boom")


class TestAgentEvents(unittest.TestCase):
    def test_agent_lifecycle(self) -> None:
        self.assertEqual(AgentStart().type, "agent_start")
        self.assertEqual(AgentEnd().type, "agent_end")

    def test_turn_lifecycle(self) -> None:
        self.assertEqual(TurnStart().type, "turn_start")
        end = TurnEnd(assistant_message=AssistantMessage())
        self.assertEqual(end.type, "turn_end")
        self.assertEqual(end.tool_results, [])

    def test_message_delta(self) -> None:
        event = MessageDelta(delta="chunk")
        self.assertEqual(event.delta, "chunk")


if __name__ == "__main__":
    unittest.main()
