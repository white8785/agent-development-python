"""Tests for operational safety modes (ask/agent)."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator

from agent.loop import _execute_tool_call, agent_loop
from agent.tools import builtin_tools, get_tools_for_mode
from agent.types import (
    AssistantMessage,
    Context,
    Mode,
    StreamDone,
    StreamToolCallEnd,
    TextContent,
    Tool,
    ToolCall,
    ToolExecutionEnd,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_read_only_tool(name: str = "reader") -> Tool:
    async def execute(text: str = "default") -> str:
        return f"read: {text}"

    return Tool(
        name=name,
        description="A read-only tool",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
        execute=execute,
        read_only=True,
    )


def _make_write_tool(name: str = "writer") -> Tool:
    async def execute(text: str = "default") -> str:
        return f"wrote: {text}"

    return Tool(
        name=name,
        description="A write tool",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
        execute=execute,
        read_only=False,
    )


async def _collect_events(event_iter: AsyncIterator) -> list:
    events = []
    async for event in event_iter:
        events.append(event)
    return events


# ---------------------------------------------------------------------------
# Mock stream functions
# ---------------------------------------------------------------------------


def _make_tool_call_stream(tool_name: str, arguments: dict | None = None):
    """Create a stream function that returns a single tool call then stops."""

    async def stream_fn(
        model: str,
        context: Context,
        api_key: str,
        base_url: str,
    ) -> AsyncIterator:
        assistant_count = sum(1 for m in context.messages if m.role == "assistant")

        if assistant_count == 0:
            tc = ToolCall(
                id="tc_1",
                name=tool_name,
                arguments=arguments or {"text": "hello"},
            )
            msg = AssistantMessage(
                content=[tc],
                model=model,
                stop_reason="tool_use",
            )
            yield StreamToolCallEnd(tool_call=tc)
            yield StreamDone(message=msg)
        else:
            msg = AssistantMessage(
                content=[TextContent(text="Done.")],
                model=model,
                stop_reason="stop",
            )
            yield StreamDone(message=msg)

    return stream_fn


# ---------------------------------------------------------------------------
# get_tools_for_mode tests
# ---------------------------------------------------------------------------


class TestGetToolsForMode(unittest.TestCase):
    def test_ask_mode_returns_only_read_only_tools(self) -> None:
        tools = get_tools_for_mode(Mode.ASK)
        for tool in tools:
            self.assertTrue(
                tool.read_only,
                f"Tool '{tool.name}' is not read_only but was returned in ask mode",
            )

    def test_ask_mode_includes_read_file_and_list_files(self) -> None:
        tools = get_tools_for_mode(Mode.ASK)
        names = {t.name for t in tools}
        self.assertIn("read_file", names)
        self.assertIn("list_files", names)

    def test_ask_mode_excludes_write_file_and_run_command(self) -> None:
        tools = get_tools_for_mode(Mode.ASK)
        names = {t.name for t in tools}
        self.assertNotIn("write_file", names)
        self.assertNotIn("run_command", names)

    def test_agent_mode_returns_all_tools(self) -> None:
        tools = get_tools_for_mode(Mode.AGENT)
        names = {t.name for t in tools}
        self.assertEqual(names, {t.name for t in builtin_tools})

    def test_agent_mode_returns_copies(self) -> None:
        """Returned list is a copy, not the original builtin_tools list."""
        tools = get_tools_for_mode(Mode.AGENT)
        self.assertIsNot(tools, builtin_tools)
        self.assertEqual(len(tools), len(builtin_tools))


# ---------------------------------------------------------------------------
# Tool read_only flag tests
# ---------------------------------------------------------------------------


class TestToolReadOnlyFlag(unittest.TestCase):
    def test_builtin_read_only_tags(self) -> None:
        """Verify the exact read_only tags on builtin tools."""
        by_name = {t.name: t for t in builtin_tools}
        self.assertTrue(by_name["read_file"].read_only)
        self.assertTrue(by_name["list_files"].read_only)
        self.assertFalse(by_name["write_file"].read_only)
        self.assertFalse(by_name["run_command"].read_only)

    def test_default_read_only_is_false(self) -> None:
        async def noop() -> str:
            return ""

        tool = Tool(
            name="test",
            description="test",
            parameters={"type": "object", "properties": {}},
            execute=noop,
        )
        self.assertFalse(tool.read_only)


# ---------------------------------------------------------------------------
# _execute_tool_call mode enforcement (defense-in-depth)
# ---------------------------------------------------------------------------


class TestExecuteToolCallModeEnforcement(unittest.TestCase):
    def test_ask_mode_rejects_non_read_only_tool(self) -> None:
        write_tool = _make_write_tool("writer")
        tc = ToolCall(id="tc_1", name="writer", arguments={"text": "hi"})
        result = asyncio.run(_execute_tool_call(tc, [write_tool], mode=Mode.ASK))
        self.assertTrue(result.is_error)
        self.assertIn("not available in ask mode", result.content)

    def test_ask_mode_allows_read_only_tool(self) -> None:
        read_tool = _make_read_only_tool("reader")
        tc = ToolCall(id="tc_1", name="reader", arguments={"text": "hi"})
        result = asyncio.run(_execute_tool_call(tc, [read_tool], mode=Mode.ASK))
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "read: hi")

    def test_agent_mode_allows_non_read_only_tool(self) -> None:
        write_tool = _make_write_tool("writer")
        tc = ToolCall(id="tc_1", name="writer", arguments={"text": "hi"})
        result = asyncio.run(_execute_tool_call(tc, [write_tool], mode=Mode.AGENT))
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "wrote: hi")

    def test_agent_mode_allows_read_only_tool(self) -> None:
        read_tool = _make_read_only_tool("reader")
        tc = ToolCall(id="tc_1", name="reader", arguments={"text": "hi"})
        result = asyncio.run(_execute_tool_call(tc, [read_tool], mode=Mode.AGENT))
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "read: hi")


# ---------------------------------------------------------------------------
# agent_loop mode enforcement (integration)
# ---------------------------------------------------------------------------


class TestAgentLoopModeEnforcement(unittest.TestCase):
    def test_ask_mode_rejects_write_tool_in_loop(self) -> None:
        """Even if a write tool is in context.tools, ask mode rejects it."""
        write_tool = _make_write_tool("writer")
        read_tool = _make_read_only_tool("reader")
        context = Context(
            system_prompt="test",
            tools=[read_tool, write_tool],
        )

        stream_fn = _make_tool_call_stream("writer")
        events = asyncio.run(
            _collect_events(
                agent_loop(
                    prompt="do it",
                    context=context,
                    stream_fn=stream_fn,
                    model="m",
                    api_key="k",
                    base_url="http://localhost",
                    mode=Mode.ASK,
                )
            )
        )

        # Find tool execution results
        exec_ends = [e for e in events if isinstance(e, ToolExecutionEnd)]
        self.assertEqual(len(exec_ends), 1)
        self.assertTrue(exec_ends[0].is_error)
        self.assertIn("not available in ask mode", exec_ends[0].result)

    def test_agent_mode_allows_write_tool_in_loop(self) -> None:
        write_tool = _make_write_tool("writer")
        context = Context(
            system_prompt="test",
            tools=[write_tool],
        )

        stream_fn = _make_tool_call_stream("writer")
        events = asyncio.run(
            _collect_events(
                agent_loop(
                    prompt="do it",
                    context=context,
                    stream_fn=stream_fn,
                    model="m",
                    api_key="k",
                    base_url="http://localhost",
                    mode=Mode.AGENT,
                )
            )
        )

        exec_ends = [e for e in events if isinstance(e, ToolExecutionEnd)]
        self.assertEqual(len(exec_ends), 1)
        self.assertFalse(exec_ends[0].is_error)
        self.assertEqual(exec_ends[0].result, "wrote: hello")

    def test_ask_mode_allows_read_only_tool_in_loop(self) -> None:
        read_tool = _make_read_only_tool("reader")
        context = Context(
            system_prompt="test",
            tools=[read_tool],
        )

        stream_fn = _make_tool_call_stream("reader")
        events = asyncio.run(
            _collect_events(
                agent_loop(
                    prompt="do it",
                    context=context,
                    stream_fn=stream_fn,
                    model="m",
                    api_key="k",
                    base_url="http://localhost",
                    mode=Mode.ASK,
                )
            )
        )

        exec_ends = [e for e in events if isinstance(e, ToolExecutionEnd)]
        self.assertEqual(len(exec_ends), 1)
        self.assertFalse(exec_ends[0].is_error)
        self.assertEqual(exec_ends[0].result, "read: hello")


# ---------------------------------------------------------------------------
# Mode enum tests
# ---------------------------------------------------------------------------


class TestModeEnum(unittest.TestCase):
    def test_mode_values(self) -> None:
        self.assertEqual(Mode.ASK, "ask")
        self.assertEqual(Mode.AGENT, "agent")

    def test_mode_from_string(self) -> None:
        self.assertEqual(Mode("ask"), Mode.ASK)
        self.assertEqual(Mode("agent"), Mode.AGENT)

    def test_invalid_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            Mode("invalid")

    def test_mode_is_str(self) -> None:
        """Mode is a StrEnum so it works as a plain string."""
        self.assertIsInstance(Mode.ASK, str)
        self.assertIsInstance(Mode.AGENT, str)


# ---------------------------------------------------------------------------
# Mode switching tests
# ---------------------------------------------------------------------------


class TestModeSwitching(unittest.TestCase):
    def test_switch_from_ask_to_agent_expands_tools(self) -> None:
        context = Context(
            system_prompt="test",
            tools=get_tools_for_mode(Mode.ASK),
        )
        ask_count = len(context.tools)

        # Switch to agent mode
        context.tools = get_tools_for_mode(Mode.AGENT)
        agent_count = len(context.tools)

        self.assertGreater(agent_count, ask_count)
        self.assertEqual(agent_count, len(builtin_tools))

    def test_switch_from_agent_to_ask_restricts_tools(self) -> None:
        context = Context(
            system_prompt="test",
            tools=get_tools_for_mode(Mode.AGENT),
        )
        agent_count = len(context.tools)

        # Switch to ask mode
        context.tools = get_tools_for_mode(Mode.ASK)
        ask_count = len(context.tools)

        self.assertLess(ask_count, agent_count)
        for tool in context.tools:
            self.assertTrue(tool.read_only)

    def test_tool_result_error_message_includes_tool_name(self) -> None:
        """When a tool is rejected in ask mode, the error names the tool."""
        write_tool = _make_write_tool("dangerous_writer")
        tc = ToolCall(id="tc_1", name="dangerous_writer", arguments={"text": "x"})
        result = asyncio.run(_execute_tool_call(tc, [write_tool], mode=Mode.ASK))
        self.assertIn("dangerous_writer", result.content)


if __name__ == "__main__":
    unittest.main()
