"""Textual TUI for the agent-pi project.

Launch with ``uv run python -m agent`` or via the ``agent`` console script.
"""

from __future__ import annotations

from agent.tui.app import AgentApp


def main() -> None:
    """Entry point: create and run the Textual TUI application."""
    app = AgentApp()
    app.run()


__all__ = ["AgentApp", "main"]
