"""Chat panel widget for displaying the conversation.

Wraps a Textual RichLog to show user messages, streaming assistant text,
tool invocations, tool results, and errors with appropriate styling.
"""

from __future__ import annotations

import json
import logging

from rich.markup import escape
from textual.widget import Widget
from textual.widgets import RichLog

from agent.types import (
    AssistantMessage,
    Message,
    TextContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)

logger = logging.getLogger(__name__)

# Maximum characters shown for tool arguments and results in the chat
_ARG_PREVIEW_LIMIT = 80
_RESULT_PREVIEW_LIMIT = 300


class ChatPanel(Widget):
    """Scrollable chat panel showing the conversation history.

    Provides methods for appending user messages, streaming assistant text,
    tool call/result displays, and errors. All rendering uses Rich markup
    through the underlying RichLog widget.
    """

    DEFAULT_CSS = """
    ChatPanel {
        height: 1fr;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._is_streaming = False

    def compose(self):
        yield RichLog(id="chat-log", wrap=True, markup=True, auto_scroll=True)

    @property
    def _log(self) -> RichLog:
        return self.query_one("#chat-log", RichLog)

    def append_user(self, text: str) -> None:
        """Display a user message in the chat."""
        self._end_streaming_if_needed()
        self._log.write(f"\n[bold cyan]you>[/bold cyan] {escape(text)}")

    def append_text_delta(self, delta: str) -> None:
        """Append a streaming text chunk from the assistant.

        The first delta in a message writes the 'assistant>' prefix.
        Subsequent deltas append to the same line group.
        """
        if not self._is_streaming:
            prefix = "[bold magenta]assistant>[/bold magenta]"
            self._log.write(f"\n{prefix} {escape(delta)}", shrink=False)
            self._is_streaming = True
        else:
            self._log.write(escape(delta), shrink=False)

    def end_assistant_message(self) -> None:
        """Mark the end of a streaming assistant message."""
        self._end_streaming_if_needed()

    def append_tool_call(self, name: str, args: dict) -> None:
        """Display a tool invocation in the chat."""
        self._end_streaming_if_needed()
        args_preview = _format_args_preview(args)
        tool_label = "[dim yellow][tool][/dim yellow]"
        tool_name = f"[yellow]{escape(name)}[/yellow]"
        self._log.write(f"  {tool_label} {tool_name}({args_preview})")

    def append_tool_result(self, name: str, result: str, *, is_error: bool = False) -> None:
        """Display a tool result preview in the chat."""
        preview = _truncate(result, _RESULT_PREVIEW_LIMIT)
        if is_error:
            self._log.write(f"  [red][error][/red] {escape(preview)}")
        else:
            self._log.write(f"  [dim][result][/dim] {escape(preview)}")

    def append_error(self, text: str) -> None:
        """Display an error message in the chat."""
        self._end_streaming_if_needed()
        self._log.write(f"\n[bold red]error>[/bold red] {escape(text)}")

    def clear_chat(self) -> None:
        """Clear all content from the chat log."""
        self._end_streaming_if_needed()
        self._log.clear()

    def load_history(self, messages: list[Message]) -> None:
        """Replay a list of messages into the chat panel.

        Used when switching between agent sessions to show existing history.
        """
        self.clear_chat()
        for msg in messages:
            match msg:
                case UserMessage(content=content):
                    self.append_user(content)
                case AssistantMessage(content=blocks):
                    for block in blocks:
                        match block:
                            case TextContent(text=text):
                                self.append_text_delta(text)
                            case ToolCall(name=name, arguments=args):
                                self.append_tool_call(name, args)
                    self.end_assistant_message()
                case ToolResultMessage(tool_name=name, content=content, is_error=is_err):
                    self.append_tool_result(name, content, is_error=is_err)

    def _end_streaming_if_needed(self) -> None:
        """Reset the streaming state if currently streaming."""
        if self._is_streaming:
            self._is_streaming = False


def _format_args_preview(args: dict) -> str:
    """Format tool arguments for a compact preview in the chat."""
    parts: list[str] = []
    for key, value in args.items():
        text = json.dumps(value) if not isinstance(value, str) else value
        text = _truncate(text, _ARG_PREVIEW_LIMIT)
        parts.append(f"{key}={escape(text)}")
    return ", ".join(parts)


def _truncate(text: str, limit: int) -> str:
    """Truncate text to a maximum length, collapsing newlines."""
    collapsed = text.replace("\n", "\\n")
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed
