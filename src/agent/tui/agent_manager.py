"""Multi-agent session management for the TUI.

Each agent session holds its own conversation context, mode, and model.
The AgentManager tracks all sessions and provides create/switch/delete
operations.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from agent.stream import DEFAULT_BASE_URL, DEFAULT_MODEL
from agent.tools import get_tools_for_mode
from agent.types import Context, Mode

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful coding assistant with access to tools for reading files, "
    "writing files, running shell commands, and listing directory contents. "
    "Use these tools to help the user with their tasks. Be concise and direct."
)


@dataclass
class AgentSession:
    """A single agent session with its own context and configuration."""

    name: str
    context: Context
    mode: Mode
    model: str
    is_streaming: bool = False


@dataclass
class AgentManager:
    """Manages multiple named agent sessions.

    Auto-creates a default 'agent-1' session on init.
    Provides create/switch/delete/list operations and an ``active``
    property for the currently selected session.
    """

    sessions: dict[str, AgentSession] = field(default_factory=dict)
    active_name: str | None = None

    def __post_init__(self) -> None:
        if not self.sessions:
            self.create("agent-1")

    def create(
        self,
        name: str,
        model: str | None = None,
        mode: Mode | None = None,
        system_prompt: str | None = None,
    ) -> AgentSession:
        """Create a new agent session and make it active.

        Raises ``ValueError`` if a session with the given name already exists.
        """
        if name in self.sessions:
            msg = f"Session '{name}' already exists"
            raise ValueError(msg)

        resolved_model = model or os.environ.get("MODEL", DEFAULT_MODEL)
        resolved_mode = mode or _mode_from_env()
        resolved_prompt = system_prompt or SYSTEM_PROMPT

        context = Context(
            system_prompt=resolved_prompt,
            tools=get_tools_for_mode(resolved_mode),
        )

        session = AgentSession(
            name=name,
            context=context,
            mode=resolved_mode,
            model=resolved_model,
        )
        self.sessions[name] = session
        self.active_name = name
        logger.info(
            "Created session '%s' (model=%s, mode=%s)", name, resolved_model, resolved_mode
        )
        return session

    def switch(self, name: str) -> AgentSession:
        """Switch the active session to the named one.

        Raises ``KeyError`` if the session does not exist.
        """
        if name not in self.sessions:
            msg = f"Session '{name}' not found"
            raise KeyError(msg)
        self.active_name = name
        return self.sessions[name]

    def delete(self, name: str) -> None:
        """Remove a session by name.

        Raises ``KeyError`` if the session does not exist.
        If the deleted session was active, switches to another session
        or sets active to ``None``.
        """
        if name not in self.sessions:
            msg = f"Session '{name}' not found"
            raise KeyError(msg)
        del self.sessions[name]
        if self.active_name == name:
            self.active_name = next(iter(self.sessions), None)
        logger.info("Deleted session '%s'", name)

    @property
    def active(self) -> AgentSession | None:
        """Return the currently active session, or ``None`` if no sessions exist."""
        if self.active_name is None:
            return None
        return self.sessions.get(self.active_name)

    def list_sessions(self) -> list[str]:
        """Return a list of all session names in creation order."""
        return list(self.sessions.keys())

    @property
    def api_key(self) -> str:
        """LiteLLM API key from environment."""
        return os.environ.get("LITELLM_API_KEY", "")

    @property
    def base_url(self) -> str:
        """LiteLLM base URL from environment."""
        return os.environ.get("LITELLM_BASE_URL", DEFAULT_BASE_URL)


def _mode_from_env() -> Mode:
    """Read the initial mode from the MODE environment variable."""
    mode_env = os.environ.get("MODE", "ask").lower()
    try:
        return Mode(mode_env)
    except ValueError:
        logger.warning("Invalid MODE '%s', defaulting to 'ask'", mode_env)
        return Mode.ASK
