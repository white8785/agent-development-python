"""Input bar widget for the TUI.

Provides a text input area with mode/model status labels. Pressing Enter
submits the current text and posts a ``Submitted`` message to the parent app.
"""

from __future__ import annotations

from textual import on
from textual.message import Message as TextualMessage
from textual.widget import Widget
from textual.widgets import Label, TextArea

from agent.types import Mode


class InputBar(Widget):
    """Bottom input bar with a TextArea and status indicators.

    Posts ``InputBar.Submitted`` when the user presses Enter with non-empty text.
    The input is cleared after submission.
    """

    DEFAULT_CSS = """
    InputBar {
        height: 5;
        dock: bottom;
        layout: grid;
        grid-size: 3 1;
        grid-columns: 1fr auto auto;
        padding: 0 1;
        background: $surface;
        border-top: solid $primary;
    }

    InputBar TextArea {
        column-span: 1;
        height: 100%;
    }

    InputBar .status-label {
        width: auto;
        height: 100%;
        padding: 1 1;
        content-align: center middle;
    }

    InputBar #mode-label {
        color: $text;
        text-style: bold;
    }

    InputBar #model-label {
        color: $text-muted;
    }
    """

    class Submitted(TextualMessage):
        """Posted when the user submits text from the input bar."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, mode: Mode = Mode.ASK, model: str = "sonnet", **kwargs) -> None:
        super().__init__(**kwargs)
        self._mode = mode
        self._model = model

    def compose(self):
        yield TextArea(id="input-area")
        yield Label(f"[{self._mode}]", id="mode-label", classes="status-label")
        yield Label(self._model, id="model-label", classes="status-label")

    def on_mount(self) -> None:
        """Focus the input area when the widget is mounted."""
        text_area = self.query_one("#input-area", TextArea)
        text_area.focus()

    @on(TextArea.Changed, "#input-area")
    def _on_text_changed(self, event: TextArea.Changed) -> None:
        """Intercept Enter key presses by watching for newlines.

        When a newline appears in the text, treat it as a submit action:
        strip the newline, post the Submitted message, and clear the input.
        """
        text_area = self.query_one("#input-area", TextArea)
        current = text_area.text
        if "\n" in current:
            # Extract the text before the newline
            content = current.replace("\n", "").strip()
            text_area.clear()
            if content:
                self.post_message(self.Submitted(content))

    def update_status(self, mode: Mode, model: str) -> None:
        """Update the mode and model status labels."""
        self._mode = mode
        self._model = model
        self.query_one("#mode-label", Label).update(f"[{mode}]")
        self.query_one("#model-label", Label).update(model)

    def focus_input(self) -> None:
        """Explicitly focus the text input area."""
        self.query_one("#input-area", TextArea).focus()
