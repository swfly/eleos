"""Context pane widget — shows full LLM prompt/response for inspection.

Toggled via keybind (F2). Overlays or replaces the dashboard when visible.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import RichLog, Static
from textual.widget import Widget


class ContextPane(Widget):
    """Debug pane showing the last LLM prompt and response."""

    DEFAULT_CSS = """
    ContextPane {
        width: 1fr;
        height: 1fr;
        border: solid $error;
        padding: 1;
        display: none;
    }

    ContextPane.visible {
        display: block;
    }

    ContextPane > #context-header {
        text-style: bold;
        color: $warning;
        margin-bottom: 1;
    }

    ContextPane > #context-log {
        height: 1fr;
    }
    """

    def compose(self) -> ComposeResult:
        yield Static("LLM Context (F2 to close)", id="context-header")
        yield RichLog(highlight=True, markup=True, wrap=True, id="context-log")

    def show_context(self, prompt: str, response: str) -> None:
        """Update the pane with the latest prompt and response."""
        log = self.query_one("#context-log", RichLog)
        log.clear()
        log.write("[bold cyan]━━━ PROMPT ━━━[/bold cyan]")
        log.write(prompt)
        log.write("")
        log.write("[bold green]━━━ RESPONSE ━━━[/bold green]")
        log.write(response)

    def toggle(self) -> None:
        """Toggle visibility."""
        self.toggle_class("visible")
