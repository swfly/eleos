"""Dialog zone widget — scrollable chat/log pane with input.

All log content is written to .eleos/session.log for easy access.
"""

from __future__ import annotations

from pathlib import Path

from textual import events
from textual.app import ComposeResult
from textual.widgets import Input, RichLog, Static
from textual.widget import Widget
from textual.message import Message

from rich.text import Text


class DialogSubmit(Message):
    """Fired when the user submits input in the dialog."""

    def __init__(self, value: str) -> None:
        super().__init__()
        self.value = value


class ObserverSubmit(Message):
    """Fired when the user asks a question in the Observer dialog."""

    def __init__(self, value: str) -> None:
        super().__init__()
        self.value = value


class DialogZone(Widget):
    """Left pane: scrollable log of agent messages with input at bottom.

    All output is also written to .eleos/session.log.
    """

    DEFAULT_CSS = """
    DialogZone {
        width: 3fr;
        min-width: 0;
        height: 1fr;
        border: solid $primary;
    }

    DialogZone > #dialog-header {
        height: 1;
        padding-left: 1;
        color: $success;
        text-style: bold;
    }

    DialogZone > RichLog {
        height: 1fr;
        border-bottom: solid $surface;
        overflow-x: hidden;
        overflow-y: scroll;
    }

    DialogZone > Input {
        dock: bottom;
        height: 3;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._log_file = Path(".eleos") / "session.log"
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log_file.write_text("", encoding="utf-8")

    def compose(self) -> ComposeResult:
        yield Static("Agent", id="dialog-header")
        yield RichLog(
            highlight=True,
            markup=True,
            wrap=True,
            min_width=1,
            auto_scroll=False,
            id="dialog-log",
        )
        yield Input(
            placeholder="Add context, /ask a log question, or /reject [reason]",
            id="dialog-input",
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle user input submission."""
        value = event.value.strip()
        if not value:
            return
        event.input.clear()
        self.post_message(DialogSubmit(value))

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Scroll the log even when the pointer is over the input or pane chrome."""
        self.scroll_log_up()
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Scroll the log even when the pointer is over the input or pane chrome."""
        self.scroll_log_down()
        event.stop()

    def scroll_log_up(self, *, page: bool = False) -> None:
        log = self.query_one("#dialog-log", RichLog)
        if page:
            log.scroll_page_up(animate=False)
        else:
            log.scroll_up(animate=False)

    def scroll_log_down(self, *, page: bool = False) -> None:
        log = self.query_one("#dialog-log", RichLog)
        if page:
            log.scroll_page_down(animate=False)
        else:
            log.scroll_down(animate=False)

    def post_log(self, text: str, role: str = "system") -> None:
        """Append a message to the log with role-based styling."""
        log = self.query_one("#dialog-log", RichLog)

        style_map = {
            "system": "dim",
            "agent": "green",
            "observer": "yellow",
            "user": "cyan bold",
            "error": "red bold",
        }
        style = style_map.get(role, "")

        rich_text = Text(text, style=style)
        follow_tail = log.is_vertical_scroll_end
        log.write(rich_text, scroll_end=follow_tail)

        # Write to log file
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")


class ObserverZone(Widget):
    """Independent Observer conversation with its own log, input, and scroll state."""

    DEFAULT_CSS = """
    ObserverZone {
        width: 2fr;
        min-width: 0;
        height: 1fr;
        border: solid $warning;
    }

    ObserverZone > #observer-header {
        height: 1;
        padding-left: 1;
        color: $warning;
        text-style: bold;
    }

    ObserverZone > RichLog {
        height: 1fr;
        border-bottom: solid $surface;
        overflow-x: hidden;
        overflow-y: scroll;
    }

    ObserverZone > Input {
        dock: bottom;
        height: 3;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._log_file = Path(".eleos") / "observer.log"
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log_file.write_text("", encoding="utf-8")

    def compose(self) -> ComposeResult:
        yield Static("Observer", id="observer-header")
        yield RichLog(
            highlight=True,
            markup=True,
            wrap=True,
            min_width=1,
            auto_scroll=False,
            id="observer-log",
        )
        yield Input(
            placeholder="Ask about the recorded session",
            id="observer-input",
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Send natural-language questions only to the Observer."""
        value = event.value.strip()
        if not value:
            return
        event.input.clear()
        self.post_log(value, role="user")
        self.post_message(ObserverSubmit(value))

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self.scroll_log_up()
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self.scroll_log_down()
        event.stop()

    def scroll_log_up(self, *, page: bool = False) -> None:
        log = self.query_one("#observer-log", RichLog)
        if page:
            log.scroll_page_up(animate=False)
        else:
            log.scroll_up(animate=False)

    def scroll_log_down(self, *, page: bool = False) -> None:
        log = self.query_one("#observer-log", RichLog)
        if page:
            log.scroll_page_down(animate=False)
        else:
            log.scroll_down(animate=False)

    def post_log(self, text: str, role: str = "observer") -> None:
        """Append one Observer conversation message without moving a scrolled view."""
        log = self.query_one("#observer-log", RichLog)
        style_map = {
            "observer": "yellow",
            "user": "cyan bold",
            "system": "dim",
            "error": "red bold",
        }
        rich_text = Text(text, style=style_map.get(role, ""))
        follow_tail = log.is_vertical_scroll_end
        log.write(rich_text, scroll_end=follow_tail)
        with open(self._log_file, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
