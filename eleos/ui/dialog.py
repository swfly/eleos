"""Dialog zone widget — scrollable chat/log pane with input.

All log content is written to .eleos/session.log for easy access.
"""

from __future__ import annotations

from pathlib import Path

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.geometry import Size
from textual.scrollbar import ScrollDown, ScrollTo, ScrollUp
from textual.widgets import Button, RichLog, Static, TextArea
from textual.widget import Widget
from textual.message import Message

from rich.text import Text


_VISIBLE_LOG_RETAIN_LINES = 2_000
_VISIBLE_LOG_TRIM_AT = 2_500


class _BoundedRichLog(RichLog):
    """Keep a responsive recent window while the complete log remains on disk."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.follow_tail = True

    def write(self, content, *args, **kwargs):
        if "scroll_end" in kwargs:
            self.follow_tail = kwargs["scroll_end"] is True
        previous_scroll_y = self.scroll_y
        result = super().write(content, *args, **kwargs)
        if len(self.lines) <= _VISIBLE_LOG_TRIM_AT:
            return result

        removed = len(self.lines) - _VISIBLE_LOG_RETAIN_LINES
        self.lines = self.lines[-_VISIBLE_LOG_RETAIN_LINES:]
        self._start_line += removed
        self._line_cache.clear()
        self.virtual_size = Size(self._widest_line_width, len(self.lines))
        self.refresh()

        if kwargs.get("scroll_end") is True:
            self.scroll_end(animate=False, immediate=True, x_axis=False)
        else:
            self.scroll_to(
                y=max(0, previous_scroll_y - removed),
                animate=False,
                immediate=True,
            )
        return result

    def user_scroll_up(self, *, page: bool = False) -> None:
        """Move immediately and stop new messages from reclaiming the viewport."""
        self.follow_tail = False
        distance = max(1, self.size.height - 1) if page else 2
        self.scroll_to(
            y=max(0, self.scroll_y - distance),
            animate=False,
            immediate=True,
        )

    def user_scroll_down(self, *, page: bool = False) -> None:
        distance = max(1, self.size.height - 1) if page else 2
        target = min(self.max_scroll_y, self.scroll_y + distance)
        self.follow_tail = target >= self.max_scroll_y
        self.scroll_to(y=target, animate=False, immediate=True)

    def scroll_home(self, *args, **kwargs) -> None:
        self.follow_tail = False
        super().scroll_home(*args, **kwargs)

    def scroll_end(self, *args, **kwargs) -> None:
        self.follow_tail = True
        super().scroll_end(*args, **kwargs)

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self.user_scroll_up()
        event.stop()

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self.user_scroll_down()
        event.stop()

    def _on_scroll_to(self, message: ScrollTo) -> None:
        target_y = self.scroll_y if message.y is None else message.y
        self.follow_tail = target_y >= self.max_scroll_y
        self.scroll_to(
            x=message.x,
            y=message.y,
            animate=False,
            immediate=True,
        )
        message.stop()

    def _on_scroll_up(self, message: ScrollUp) -> None:
        self.user_scroll_up(page=True)
        message.stop()

    def _on_scroll_down(self, message: ScrollDown) -> None:
        self.user_scroll_down(page=True)
        message.stop()


def _targets_log(event: events.MouseEvent, log: RichLog) -> bool:
    """Return whether a bubbled mouse event originated in the native log controls."""
    target = event.widget
    while target is not None:
        if target is log:
            return True
        target = target.parent
    return False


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


class _TextSubmitted(Message):
    """Internal submission event shared by both multiline composers."""

    def __init__(self, text_area: TextArea) -> None:
        super().__init__()
        self.text_area = text_area
        self.value = text_area.text


class _MultilineInput(TextArea):
    """Multiline text editor with terminal-friendly explicit submission keys."""

    BINDINGS = [
        Binding("ctrl+enter", "submit", show=False),
        Binding("ctrl+s", "submit", show=False),
    ]

    def action_submit(self) -> None:
        self.post_message(_TextSubmitted(self))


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
        scrollbar-size-vertical: 3;
    }

    DialogZone > .composer {
        dock: bottom;
        height: 6;
    }

    DialogZone > .composer > TextArea {
        width: 1fr;
        height: 100%;
    }

    DialogZone > .composer > Button {
        width: 8;
        min-width: 8;
        height: 3;
        margin-top: 1;
    }
    """

    def __init__(self, *, log_dir: Path | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._log_file = (log_dir or Path(".eleos")) / "session.log"
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log_file.write_text("", encoding="utf-8")

    def compose(self) -> ComposeResult:
        yield Static("Agent", id="dialog-header")
        yield _BoundedRichLog(
            highlight=True,
            markup=True,
            wrap=True,
            min_width=1,
            auto_scroll=False,
            id="dialog-log",
        )
        with Horizontal(classes="composer") as composer:
            composer.styles.height = 6
            composer.styles.dock = "bottom"
            yield _MultilineInput(
                placeholder="Add context, /ask, /reject [reason], or /finish [reason]",
                soft_wrap=True,
                show_line_numbers=False,
                id="dialog-input",
            )
            yield Button("Send", id="dialog-send", variant="primary")

    def on__text_submitted(self, event: _TextSubmitted) -> None:
        """Handle user input submission."""
        value = event.value.strip()
        if not value:
            return
        event.text_area.clear()
        event.text_area.focus()
        self.post_message(DialogSubmit(value))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "dialog-send":
            self.query_one("#dialog-input", _MultilineInput).action_submit()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Scroll the log even when the pointer is over the input or pane chrome."""
        if _targets_log(event, self.query_one("#dialog-log", RichLog)):
            return
        self.scroll_log_up()
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Scroll the log even when the pointer is over the input or pane chrome."""
        if _targets_log(event, self.query_one("#dialog-log", RichLog)):
            return
        self.scroll_log_down()
        event.stop()

    def scroll_log_up(self, *, page: bool = False) -> None:
        log = self.query_one("#dialog-log", _BoundedRichLog)
        log.user_scroll_up(page=page)

    def scroll_log_down(self, *, page: bool = False) -> None:
        log = self.query_one("#dialog-log", _BoundedRichLog)
        log.user_scroll_down(page=page)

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
        follow_tail = log.follow_tail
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
        scrollbar-size-vertical: 3;
    }

    ObserverZone > .composer {
        dock: bottom;
        height: 6;
    }

    ObserverZone > .composer > TextArea {
        width: 1fr;
        height: 100%;
    }

    ObserverZone > .composer > Button {
        width: 8;
        min-width: 8;
        height: 3;
        margin-top: 1;
    }
    """

    def __init__(self, *, log_dir: Path | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._log_file = (log_dir or Path(".eleos")) / "observer.log"
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log_file.write_text("", encoding="utf-8")

    def compose(self) -> ComposeResult:
        yield Static("Observer", id="observer-header")
        yield _BoundedRichLog(
            highlight=True,
            markup=True,
            wrap=True,
            min_width=1,
            auto_scroll=False,
            id="observer-log",
        )
        with Horizontal(classes="composer") as composer:
            composer.styles.height = 6
            composer.styles.dock = "bottom"
            yield _MultilineInput(
                placeholder="Ask about the recorded session",
                soft_wrap=True,
                show_line_numbers=False,
                id="observer-input",
            )
            yield Button("Send", id="observer-send", variant="warning")

    def on__text_submitted(self, event: _TextSubmitted) -> None:
        """Send natural-language questions only to the Observer."""
        value = event.value.strip()
        if not value:
            return
        event.text_area.clear()
        event.text_area.focus()
        self.post_log(value, role="user")
        self.post_message(ObserverSubmit(value))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "observer-send":
            self.query_one("#observer-input", _MultilineInput).action_submit()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        if _targets_log(event, self.query_one("#observer-log", RichLog)):
            return
        self.scroll_log_up()
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        if _targets_log(event, self.query_one("#observer-log", RichLog)):
            return
        self.scroll_log_down()
        event.stop()

    def scroll_log_up(self, *, page: bool = False) -> None:
        log = self.query_one("#observer-log", _BoundedRichLog)
        log.user_scroll_up(page=page)

    def scroll_log_down(self, *, page: bool = False) -> None:
        log = self.query_one("#observer-log", _BoundedRichLog)
        log.user_scroll_down(page=page)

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
        follow_tail = log.follow_tail
        log.write(rich_text, scroll_end=follow_tail)
        with open(self._log_file, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
