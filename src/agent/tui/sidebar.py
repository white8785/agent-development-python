"""Sidebar widget with agent list and file tree.

Contains a TabbedContent with two tabs:
- Agents: a Tree widget listing all agent sessions
- Files: a DirectoryTree showing the current working directory
"""

from __future__ import annotations

import logging
from pathlib import Path

from textual.message import Message as TextualMessage
from textual.widget import Widget
from textual.widgets import DirectoryTree, TabbedContent, TabPane, Tree

logger = logging.getLogger(__name__)


class Sidebar(Widget):
    """Left sidebar with agent list and file browser tabs.

    Posts ``Sidebar.AgentSelected`` when an agent is clicked in the tree.
    Posts ``Sidebar.FileSelected`` when a file is clicked in the directory tree.
    """

    DEFAULT_CSS = """
    Sidebar {
        width: 30;
        dock: left;
        border-right: solid $primary;
        background: $surface;
    }
    """

    class AgentSelected(TextualMessage):
        """Posted when the user clicks an agent in the tree."""

        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

    class FileSelected(TextualMessage):
        """Posted when the user clicks a file in the directory tree."""

        def __init__(self, path: Path) -> None:
            super().__init__()
            self.path = path

    def compose(self):
        with TabbedContent("Agents", "Files", id="sidebar-tabs"):
            with TabPane("Agents", id="agents-tab"):
                yield Tree("Agents", id="agent-tree")
            with TabPane("Files", id="files-tab"):
                yield DirectoryTree(Path.cwd(), id="file-tree")

    def on_mount(self) -> None:
        """Initialize the agent tree with an empty root."""
        tree = self.query_one("#agent-tree", Tree)
        tree.root.expand()

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        """Handle agent tree node selection."""
        node = event.node
        # Only fire for leaf nodes (agent names), not the root
        if node.parent is not None and node.data is not None:
            self.post_message(self.AgentSelected(str(node.data)))

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        """Handle file selection in the directory tree."""
        self.post_message(self.FileSelected(event.path))

    def refresh_agents(self, names: list[str], active_name: str | None) -> None:
        """Update the agent tree with the current session list.

        Highlights the active agent with a marker.
        """
        tree = self.query_one("#agent-tree", Tree)
        tree.root.remove_children()
        for name in names:
            marker = " *" if name == active_name else ""
            tree.root.add_leaf(f"{name}{marker}", data=name)
        tree.root.expand()

    def set_directory(self, path: Path) -> None:
        """Change the root of the file directory tree."""
        tree = self.query_one("#file-tree", DirectoryTree)
        tree.path = path
