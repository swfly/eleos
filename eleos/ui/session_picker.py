"""Startup modal for choosing a durable session archive."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Label


_NEW_SESSION = "__new_session__"
_QUIT = "__quit__"


class SessionPicker(ModalScreen[str]):
    """Select a resumable archive or start a fresh session."""

    DEFAULT_CSS = """
    SessionPicker {
        align: center middle;
        background: $background 75%;
    }

    SessionPicker > #session-picker-panel {
        width: 94%;
        max-width: 120;
        height: 84%;
        max-height: 34;
        padding: 1 2;
        border: solid $primary;
        background: $surface;
    }

    SessionPicker #session-picker-title {
        height: 2;
        text-style: bold;
    }

    SessionPicker #session-options {
        height: 1fr;
        margin-bottom: 1;
        border: solid $panel;
    }

    SessionPicker #session-picker-message {
        height: 1;
        color: $warning;
    }

    SessionPicker #session-actions {
        height: 3;
        align-horizontal: right;
    }

    SessionPicker Button {
        min-width: 16;
        margin-left: 1;
    }
    """

    BINDINGS = [("escape", "quit_picker", "Quit")]

    def __init__(self, sessions: list[dict[str, Any]]) -> None:
        super().__init__()
        self._sessions = sessions
        self._sessions_by_id = {
            str(session["session_id"]): session for session in sessions
        }
        self._row_ids = [str(session["session_id"]) for session in sessions]

    def compose(self) -> ComposeResult:
        with Vertical(id="session-picker-panel"):
            yield Label(
                f"Session archives ({len(self._sessions)})",
                id="session-picker-title",
            )
            yield DataTable(
                id="session-options",
                cursor_type="row",
                zebra_stripes=True,
            )
            yield Label("", id="session-picker-message")
            with Horizontal(id="session-actions"):
                yield Button("New Session", id="new-session")
                yield Button("Resume", variant="primary", id="resume-session")
                yield Button("Quit", id="quit-picker")

    def on_mount(self) -> None:
        table = self.query_one("#session-options", DataTable)
        table.add_column("Session", width=52)
        table.add_column("Status", width=12)
        table.add_column("Updated", width=16)
        first_resumable: int | None = None
        for index, session in enumerate(self._sessions):
            session_id = str(session["session_id"])
            table.add_row(
                _compact_title(str(session.get("title") or session_id)),
                str(session.get("status") or "unknown")[:12],
                _compact_activity(str(
                    session.get("resumed_at")
                    or session.get("started_at")
                    or "unknown"
                )),
                key=session_id,
            )
            if first_resumable is None and session.get("resumable"):
                first_resumable = index
        if first_resumable is not None:
            table.move_cursor(row=first_resumable)
        self._sync_resume_button()
        table.focus()

    def on_data_table_row_highlighted(
        self, _event: DataTable.RowHighlighted
    ) -> None:
        self._sync_resume_button()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self._resume(str(event.row_key.value))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id == "new-session":
            self.dismiss(_NEW_SESSION)
        elif button_id == "resume-session":
            session_id = self._highlighted_session_id()
            if session_id is not None:
                self._resume(session_id)
        elif button_id == "quit-picker":
            self.dismiss(_QUIT)

    def _highlighted_session_id(self) -> str | None:
        table = self.query_one("#session-options", DataTable)
        row = table.cursor_row
        return self._row_ids[row] if 0 <= row < len(self._row_ids) else None

    def _sync_resume_button(self) -> None:
        session_id = self._highlighted_session_id()
        session = self._sessions_by_id.get(session_id or "")
        self.query_one("#resume-session", Button).disabled = not bool(
            session and session.get("resumable")
        )

    def _resume(self, session_id: str) -> None:
        session = self._sessions_by_id.get(session_id)
        if session is not None and session.get("resumable"):
            self.dismiss(session_id)
            return
        self.query_one("#session-picker-message", Label).update(
            "This archive is complete or has no resumable checkpoint."
        )

    def action_quit_picker(self) -> None:
        self.dismiss(_QUIT)


__all__ = ["SessionPicker", "_NEW_SESSION", "_QUIT"]


def _compact_activity(value: str) -> str:
    """Render an ISO-like archive timestamp at stable terminal width."""
    normalized = value.strip().replace("T", " ").replace("Z", "")
    return normalized[:16] if normalized else "unknown"


def _compact_title(value: str, limit: int = 52) -> str:
    """Keep one archive title on one option row without horizontal scrolling."""
    normalized = " ".join(value.split()) or "Eleos session"
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."
