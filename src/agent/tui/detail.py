"""Detail panel widget for file previews and tool output.

Docked to the right side of the layout, hidden by default.
Toggle visibility with ctrl+d.
"""

from __future__ import annotations

import logging
from pathlib import Path

from rich.markup import escape
from rich.syntax import Syntax
from textual.widget import Widget
from textual.widgets import RichLog, Static

logger = logging.getLogger(__name__)

# File extension to Pygments lexer name mapping for syntax highlighting
_EXTENSION_TO_LEXER: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".jsx": "jsx",
    ".tsx": "tsx",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".html": "html",
    ".css": "css",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".rs": "rust",
    ".go": "go",
    ".sql": "sql",
    ".xml": "xml",
}


class DetailPanel(Widget):
    """Right-side panel for file previews, diffs, and tool output.

    Hidden by default. Toggle with ``display = not display`` or the
    app-level ``action_toggle_detail`` binding.
    """

    DEFAULT_CSS = """
    DetailPanel {
        width: 40%;
        dock: right;
        border-left: solid $primary;
        background: $surface;
        display: none;
    }

    DetailPanel #detail-title {
        height: 1;
        padding: 0 1;
        background: $accent;
        color: $text;
        text-style: bold;
    }

    DetailPanel #detail-log {
        height: 1fr;
    }
    """

    def compose(self):
        yield Static("", id="detail-title")
        yield RichLog(id="detail-log", wrap=True, markup=True, auto_scroll=False)

    @property
    def _title_widget(self) -> Static:
        return self.query_one("#detail-title", Static)

    @property
    def _log(self) -> RichLog:
        return self.query_one("#detail-log", RichLog)

    def show_file(self, path: Path) -> None:
        """Read and display a file with syntax highlighting if possible."""
        self._log.clear()
        self._title_widget.update(str(path))

        try:
            content = path.read_text(encoding="utf-8")
        except (FileNotFoundError, PermissionError, OSError) as exc:
            self._log.write(f"[red]Error reading file: {escape(str(exc))}[/red]")
            self.display = True
            return

        lexer = _EXTENSION_TO_LEXER.get(path.suffix.lower())
        if lexer:
            syntax = Syntax(content, lexer, line_numbers=True, theme="monokai")
            self._log.write(syntax)
        else:
            self._log.write(escape(content))

        self.display = True

    def show_text(self, title: str, content: str) -> None:
        """Display arbitrary text content with a title."""
        self._log.clear()
        self._title_widget.update(title)
        self._log.write(escape(content))
        self.display = True

    def clear(self) -> None:
        """Clear the detail panel content."""
        self._log.clear()
        self._title_widget.update("")
