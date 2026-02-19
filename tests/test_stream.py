"""Tests for agent.stream -- message building and stop-reason mapping."""

from __future__ import annotations

import unittest

from agent.stream import _build_messages, _build_tools, _map_stop_reason
from agent.types import (
    AssistantMessage,
    Context,
    TextContent,
    Tool,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)


class TestBuildMessages(unittest.TestCase):
    def test_system_prompt_included(self) -> None:
        ctx = Context(system_prompt="Be helpful.")
        messages = _build_messages(ctx)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], "Be helpful.")

    def test_no_system_prompt(self) -> None:
        ctx = Context()
        messages = _build_messages(ctx)
        self.assertEqual(messages, [])

    def test_user_message(self) -> None:
        ctx = Context(messages=[UserMessage(content="hello")])
        messages = _build_messages(ctx)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[0]["content"], "hello")

    def test_assistant_message_with_text(self) -> None:
        msg = AssistantMessage(content=[TextContent(text="response")])
        ctx = Context(messages=[msg])
        messages = _build_messages(ctx)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertEqual(messages[0]["content"], "response")

    def test_assistant_message_with_tool_call(self) -> None:
        tc = ToolCall(id="tc_1", name="read_file", arguments={"path": "/tmp/x"})
        msg = AssistantMessage(content=[tc])
        ctx = Context(messages=[msg])
        messages = _build_messages(ctx)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertIn("tool_calls", messages[0])
        self.assertEqual(messages[0]["tool_calls"][0]["id"], "tc_1")
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["name"], "read_file")

    def test_tool_result_message(self) -> None:
        msg = ToolResultMessage(
            tool_call_id="tc_1",
            tool_name="read_file",
            content="file contents",
        )
        ctx = Context(messages=[msg])
        messages = _build_messages(ctx)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "tool")
        self.assertEqual(messages[0]["tool_call_id"], "tc_1")
        self.assertEqual(messages[0]["content"], "file contents")

    def test_full_conversation(self) -> None:
        tc = ToolCall(id="tc_1", name="echo", arguments={"text": "hi"})
        ctx = Context(
            system_prompt="system",
            messages=[
                UserMessage(content="do something"),
                AssistantMessage(content=[tc], stop_reason="tool_use"),
                ToolResultMessage(tool_call_id="tc_1", tool_name="echo", content="echoed"),
                AssistantMessage(content=[TextContent(text="Done.")]),
            ],
        )
        messages = _build_messages(ctx)
        roles = [m["role"] for m in messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])


class TestBuildTools(unittest.TestCase):
    def test_empty_tools(self) -> None:
        ctx = Context()
        self.assertEqual(_build_tools(ctx), [])

    def test_tool_format(self) -> None:
        async def noop() -> str:
            return ""

        tool = Tool(
            name="test",
            description="A test",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}},
            execute=noop,
        )
        ctx = Context(tools=[tool])
        result = _build_tools(ctx)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["type"], "function")
        self.assertEqual(result[0]["function"]["name"], "test")
        self.assertEqual(result[0]["function"]["description"], "A test")
        self.assertIn("properties", result[0]["function"]["parameters"])


class TestMapStopReason(unittest.TestCase):
    def test_known_reasons(self) -> None:
        self.assertEqual(_map_stop_reason("stop"), "stop")
        self.assertEqual(_map_stop_reason("length"), "length")
        self.assertEqual(_map_stop_reason("tool_calls"), "tool_use")
        self.assertEqual(_map_stop_reason("function_call"), "tool_use")

    def test_unknown_reason_defaults_to_stop(self) -> None:
        self.assertEqual(_map_stop_reason("unknown_thing"), "stop")


if __name__ == "__main__":
    unittest.main()
