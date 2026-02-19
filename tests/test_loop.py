"""Tests for agent.loop -- the agent loop with mock stream functions."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator

from agent.loop import _execute_tool_call, _validate_arguments, agent_loop
from agent.types import (
    AssistantMessage,
    Context,
    MessageDelta,
    StreamDone,
    StreamTextDelta,
    StreamToolCallEnd,
    TextContent,
    Tool,
    ToolCall,
    ToolExecutionEnd,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tool(name: str = "echo") -> Tool:
    async def execute(text: str = "default") -> str:
        return f"echoed: {text}"

    return Tool(
        name=name,
        description="Echo tool",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
        execute=execute,
    )


def _make_failing_tool(name: str = "fail") -> Tool:
    async def execute() -> str:
        msg = "intentional failure"
        raise RuntimeError(msg)

    return Tool(
        name=name,
        description="Always fails",
        parameters={"type": "object", "properties": {}},
        execute=execute,
    )


async def _collect_events(event_iter: AsyncIterator) -> list:
    events = []
    async for event in event_iter:
        events.append(event)
    return events


# ---------------------------------------------------------------------------
# Mock stream functions
# ---------------------------------------------------------------------------


async def _text_only_stream(
    model: str,
    context: Context,
    api_key: str,
    base_url: str,
) -> AsyncIterator:
    """Simulates an LLM response with only text, no tool calls."""
    msg = AssistantMessage(
        content=[TextContent(text="Hello, world!")],
        model=model,
        stop_reason="stop",
    )
    yield StreamTextDelta(delta="Hello, ")
    yield StreamTextDelta(delta="world!")
    yield StreamDone(message=msg)


async def _tool_then_text_stream(
    model: str,
    context: Context,
    api_key: str,
    base_url: str,
) -> AsyncIterator:
    """First call returns a tool call, second call returns text.

    Determines which call this is by counting assistant messages in context.
    """
    assistant_count = sum(1 for m in context.messages if m.role == "assistant")

    if assistant_count == 0:
        # First call: return a tool call
        tc = ToolCall(id="tc_1", name="echo", arguments={"text": "hi"})
        msg = AssistantMessage(
            content=[tc],
            model=model,
            stop_reason="tool_use",
        )
        yield StreamToolCallEnd(tool_call=tc)
        yield StreamDone(message=msg)
    else:
        # Second call: return text
        msg = AssistantMessage(
            content=[TextContent(text="Done!")],
            model=model,
            stop_reason="stop",
        )
        yield StreamTextDelta(delta="Done!")
        yield StreamDone(message=msg)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAgentLoopTextOnly(unittest.TestCase):
    def test_text_response_yields_correct_events(self) -> None:
        context = Context(system_prompt="test")
        events = asyncio.run(
            _collect_events(
                agent_loop(
                    prompt="hi",
                    context=context,
                    stream_fn=_text_only_stream,
                    model="test-model",
                    api_key="key",
                    base_url="http://localhost",
                )
            )
        )

        types = [e.type for e in events]
        self.assertIn("agent_start", types)
        self.assertIn("agent_end", types)
        self.assertIn("turn_start", types)
        self.assertIn("turn_end", types)
        self.assertIn("message_delta", types)

        # Check text deltas are present
        deltas = [e for e in events if isinstance(e, MessageDelta)]
        combined = "".join(d.delta for d in deltas)
        self.assertEqual(combined, "Hello, world!")

    def test_context_has_user_and_assistant_messages(self) -> None:
        context = Context(system_prompt="test")
        asyncio.run(
            _collect_events(
                agent_loop(
                    prompt="hi",
                    context=context,
                    stream_fn=_text_only_stream,
                    model="m",
                    api_key="k",
                    base_url="http://localhost",
                )
            )
        )
        self.assertEqual(len(context.messages), 2)
        self.assertEqual(context.messages[0].role, "user")
        self.assertEqual(context.messages[1].role, "assistant")


class TestAgentLoopWithTools(unittest.TestCase):
    def test_tool_call_and_followup(self) -> None:
        tool = _make_tool("echo")
        context = Context(system_prompt="test", tools=[tool])
        events = asyncio.run(
            _collect_events(
                agent_loop(
                    prompt="do it",
                    context=context,
                    stream_fn=_tool_then_text_stream,
                    model="m",
                    api_key="k",
                    base_url="http://localhost",
                )
            )
        )

        types = [e.type for e in events]

        # Should have tool execution events
        self.assertIn("tool_execution_start", types)
        self.assertIn("tool_execution_end", types)

        # Should have two turns
        self.assertEqual(types.count("turn_start"), 2)
        self.assertEqual(types.count("turn_end"), 2)

        # Check tool execution result
        exec_end = next(e for e in events if isinstance(e, ToolExecutionEnd))
        self.assertEqual(exec_end.tool_name, "echo")
        self.assertEqual(exec_end.result, "echoed: hi")
        self.assertFalse(exec_end.is_error)

    def test_context_has_all_messages_after_tool_loop(self) -> None:
        tool = _make_tool("echo")
        context = Context(system_prompt="test", tools=[tool])
        asyncio.run(
            _collect_events(
                agent_loop(
                    prompt="go",
                    context=context,
                    stream_fn=_tool_then_text_stream,
                    model="m",
                    api_key="k",
                    base_url="http://localhost",
                )
            )
        )
        # user, assistant (tool_use), tool_result, assistant (text)
        roles = [m.role for m in context.messages]
        self.assertEqual(roles, ["user", "assistant", "tool_result", "assistant"])


class TestExecuteToolCall(unittest.TestCase):
    def test_successful_execution(self) -> None:
        tool = _make_tool("echo")
        tc = ToolCall(id="tc_1", name="echo", arguments={"text": "test"})
        result = asyncio.run(_execute_tool_call(tc, [tool]))
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "echoed: test")

    def test_tool_not_found(self) -> None:
        tc = ToolCall(id="tc_1", name="missing", arguments={})
        result = asyncio.run(_execute_tool_call(tc, []))
        self.assertTrue(result.is_error)
        self.assertIn("not found", result.content)

    def test_validation_error(self) -> None:
        tool = Tool(
            name="strict",
            description="Strict tool",
            parameters={
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
            execute=lambda count: "ok",
        )
        tc = ToolCall(id="tc_1", name="strict", arguments={"count": "not_an_int"})
        result = asyncio.run(_execute_tool_call(tc, [tool]))
        self.assertTrue(result.is_error)
        self.assertIn("invalid arguments", result.content)

    def test_execution_exception(self) -> None:
        tool = _make_failing_tool("fail")
        tc = ToolCall(id="tc_1", name="fail", arguments={})
        result = asyncio.run(_execute_tool_call(tc, [tool]))
        self.assertTrue(result.is_error)
        self.assertIn("intentional failure", result.content)


class TestValidateArguments(unittest.TestCase):
    def test_valid_arguments(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        self.assertIsNone(_validate_arguments({"name": "alice"}, schema))

    def test_missing_required(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        error = _validate_arguments({}, schema)
        self.assertIsNotNone(error)
        self.assertIn("name", error)

    def test_wrong_type(self) -> None:
        schema = {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
        }
        error = _validate_arguments({"count": "abc"}, schema)
        self.assertIsNotNone(error)


if __name__ == "__main__":
    unittest.main()
