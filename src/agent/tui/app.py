"""Main Textual application for the agent TUI.

Composes the sidebar, chat panel, detail panel, and input bar into a
three-column layout. Handles keybindings, agent loop integration, and
event routing between widgets.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.widgets import Footer, Header
from textual.worker import Worker, WorkerCancelled

from agent.loop import agent_loop
from agent.stream import stream_completion
from agent.tools import get_tools_for_mode
from agent.types import (
    AgentEnd,
    AgentStart,
    MessageDelta,
    Mode,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnEnd,
    TurnStart,
)

from .agent_manager import AgentManager
from .chat import ChatPanel
from .detail import DetailPanel
from .input_bar import InputBar
from .sidebar import Sidebar

logger = logging.getLogger(__name__)


class AgentApp(App):
    """The main agent TUI application.

    Manages multiple agent sessions, streams LLM responses, and displays
    tool executions in a three-panel layout.
    """

    CSS_PATH = "styles.tcss"
    TITLE = "agent-pi"
    SUB_TITLE = "Python agent TUI"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+n", "new_agent", "New Agent"),
        Binding("ctrl+w", "close_agent", "Close Agent"),
        Binding("ctrl+b", "toggle_sidebar", "Toggle Sidebar"),
        Binding("ctrl+d", "toggle_detail", "Toggle Detail"),
        Binding("ctrl+m", "toggle_mode", "Toggle Mode"),
        Binding("escape", "abort", "Abort Stream"),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.manager = AgentManager()
        self._current_worker: Worker | None = None

    def compose(self) -> ComposeResult:
        session = self.manager.active
        mode = session.mode if session else Mode.ASK
        model = session.model if session else "sonnet"

        yield Header()
        yield Sidebar(id="sidebar")
        yield ChatPanel(id="chat-panel")
        yield DetailPanel(id="detail-panel")
        yield InputBar(mode=mode, model=model, id="input-bar")
        yield Footer()

    def on_mount(self) -> None:
        """Sync sidebar with initial sessions after mount."""
        self._refresh_sidebar()
        session = self.manager.active
        if session:
            self.sub_title = f"{session.model} | {session.mode}"

    # -----------------------------------------------------------------
    # Input handling
    # -----------------------------------------------------------------

    def on_input_bar_submitted(self, event: InputBar.Submitted) -> None:
        """Handle user message submission from the input bar."""
        session = self.manager.active
        if session is None:
            self.query_one("#chat-panel", ChatPanel).append_error("No active agent session.")
            return

        if session.is_streaming:
            self.query_one("#chat-panel", ChatPanel).append_error(
                "Agent is still processing. Press Escape to abort."
            )
            return

        prompt = event.text
        chat = self.query_one("#chat-panel", ChatPanel)
        chat.append_user(prompt)

        self._current_worker = self._run_agent_loop(prompt, session.name)

    # -----------------------------------------------------------------
    # Agent loop worker
    # -----------------------------------------------------------------

    @work(exclusive=True, thread=False)
    async def _run_agent_loop(self, prompt: str, session_name: str) -> None:
        """Run the agent loop as an async worker.

        Consumes the ``agent_loop()`` async generator and routes each event
        to the appropriate widget method.
        """
        session = self.manager.sessions.get(session_name)
        if session is None:
            return

        session.is_streaming = True
        chat = self.query_one("#chat-panel", ChatPanel)
        detail = self.query_one("#detail-panel", DetailPanel)

        try:
            async for event in agent_loop(
                prompt=prompt,
                context=session.context,
                stream_fn=stream_completion,
                model=session.model,
                api_key=self.manager.api_key,
                base_url=self.manager.base_url,
                mode=session.mode,
            ):
                match event:
                    case AgentStart():
                        pass
                    case TurnStart():
                        pass
                    case MessageDelta(delta=delta):
                        chat.append_text_delta(delta)
                    case ToolExecutionStart(tool_name=name, arguments=args):
                        chat.end_assistant_message()
                        chat.append_tool_call(name, args)
                    case ToolExecutionEnd(
                        tool_name=name,
                        result=result,
                        is_error=is_err,
                    ):
                        chat.append_tool_result(name, result, is_error=is_err)
                        # Show file content in detail panel for read_file
                        if name == "read_file" and not is_err:
                            path_arg = _extract_path_arg(session, name)
                            if path_arg:
                                detail.show_file(Path(path_arg))
                            else:
                                detail.show_text("read_file result", result)
                    case TurnEnd():
                        chat.end_assistant_message()
                    case AgentEnd():
                        pass
                    case _:
                        pass
        except WorkerCancelled:
            chat.end_assistant_message()
            chat.append_error("Stream aborted.")
        except Exception as exc:
            logger.exception("Agent loop error")
            chat.end_assistant_message()
            chat.append_error(str(exc))
        finally:
            session.is_streaming = False
            self._current_worker = None

    # -----------------------------------------------------------------
    # Sidebar event handlers
    # -----------------------------------------------------------------

    def on_sidebar_agent_selected(self, event: Sidebar.AgentSelected) -> None:
        """Switch to the selected agent session."""
        try:
            session = self.manager.switch(event.name)
        except KeyError:
            return

        chat = self.query_one("#chat-panel", ChatPanel)
        chat.load_history(session.context.messages)

        input_bar = self.query_one("#input-bar", InputBar)
        input_bar.update_status(session.mode, session.model)
        self.sub_title = f"{session.model} | {session.mode}"
        self._refresh_sidebar()

    def on_sidebar_file_selected(self, event: Sidebar.FileSelected) -> None:
        """Show a file preview in the detail panel."""
        detail = self.query_one("#detail-panel", DetailPanel)
        detail.show_file(event.path)

    # -----------------------------------------------------------------
    # Actions (keybindings)
    # -----------------------------------------------------------------

    def action_new_agent(self) -> None:
        """Create a new agent session with an auto-generated name."""
        existing = self.manager.list_sessions()
        counter = len(existing) + 1
        while f"agent-{counter}" in self.manager.sessions:
            counter += 1
        name = f"agent-{counter}"

        session = self.manager.create(name)
        chat = self.query_one("#chat-panel", ChatPanel)
        chat.clear_chat()

        input_bar = self.query_one("#input-bar", InputBar)
        input_bar.update_status(session.mode, session.model)
        self.sub_title = f"{session.model} | {session.mode}"
        self._refresh_sidebar()
        self.notify(f"Created agent: {name}")

    def action_close_agent(self) -> None:
        """Close the currently active agent session."""
        session = self.manager.active
        if session is None:
            return

        name = session.name
        if session.is_streaming:
            self.notify("Cannot close agent while streaming.", severity="warning")
            return

        self.manager.delete(name)
        self._refresh_sidebar()

        # Switch chat to the new active session (or clear)
        new_active = self.manager.active
        chat = self.query_one("#chat-panel", ChatPanel)
        input_bar = self.query_one("#input-bar", InputBar)
        if new_active:
            chat.load_history(new_active.context.messages)
            input_bar.update_status(new_active.mode, new_active.model)
            self.sub_title = f"{new_active.model} | {new_active.mode}"
        else:
            chat.clear_chat()
            self.sub_title = "no active agent"

        self.notify(f"Closed agent: {name}")

    def action_toggle_sidebar(self) -> None:
        """Toggle sidebar visibility."""
        sidebar = self.query_one("#sidebar", Sidebar)
        sidebar.display = not sidebar.display

    def action_toggle_detail(self) -> None:
        """Toggle detail panel visibility."""
        detail = self.query_one("#detail-panel", DetailPanel)
        detail.display = not detail.display

    def action_toggle_mode(self) -> None:
        """Toggle the active session between ask and agent modes."""
        session = self.manager.active
        if session is None:
            return

        new_mode = Mode.AGENT if session.mode == Mode.ASK else Mode.ASK
        session.mode = new_mode
        session.context.tools = get_tools_for_mode(new_mode)

        input_bar = self.query_one("#input-bar", InputBar)
        input_bar.update_status(new_mode, session.model)
        self.sub_title = f"{session.model} | {new_mode}"

        tool_names = [t.name for t in session.context.tools]
        self.notify(f"Mode: {new_mode} | Tools: {', '.join(tool_names)}")

    def action_abort(self) -> None:
        """Cancel the current streaming worker."""
        if self._current_worker is not None and self._current_worker.is_running:
            self._current_worker.cancel()
            self.notify("Aborting stream...")

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _refresh_sidebar(self) -> None:
        """Sync the sidebar agent tree with the manager state."""
        sidebar = self.query_one("#sidebar", Sidebar)
        sidebar.refresh_agents(
            self.manager.list_sessions(),
            self.manager.active_name,
        )


def _extract_path_arg(session, tool_name: str) -> str | None:
    """Extract the 'path' argument from the last tool call matching the name.

    Walks the context messages in reverse to find the most recent
    ToolExecutionStart-equivalent (which is the AssistantMessage containing
    the ToolCall). Returns the path argument string or None.
    """
    from agent.types import AssistantMessage, ToolCall

    for msg in reversed(session.context.messages):
        if not isinstance(msg, AssistantMessage):
            continue
        for block in msg.content:
            if isinstance(block, ToolCall) and block.name == tool_name:
                return block.arguments.get("path")
    return None
