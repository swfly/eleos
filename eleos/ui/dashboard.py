"""Dashboard widget — live-updating optimization stats panel."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static, DataTable
from textual.widget import Widget
from rich.text import Text

from eleos.messages import AgentState, OptimizationState


class Dashboard(Widget):
    """Right pane: live stats showing accepted changes, timing, and history."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._turn_summaries: list[tuple[str, str]] = []
        self._current_phase = AgentState.IDLE.name

    DEFAULT_CSS = """
    Dashboard {
        width: 2fr;
        min-width: 0;
        height: 1fr;
        border: solid $secondary;
        padding: 1;
    }

    Dashboard > .section-header {
        text-style: bold;
        margin-top: 1;
    }

    Dashboard > #state-label {
        color: $warning;
        text-style: bold;
    }

    Dashboard > #hotspots-table {
        height: auto;
        max-height: 12;
        margin-top: 1;
    }

    Dashboard > #history-table {
        height: auto;
        max-height: 10;
        margin-top: 1;
    }

    Dashboard > #recent-turns {
        height: 7;
        margin-top: 1;
        overflow-y: hidden;
    }
    """

    def compose(self) -> ComposeResult:
        yield Static("⏸ IDLE", id="state-label")
        yield Static("", id="target-label")
        yield Static("", id="timing-label")
        yield Static("", id="accepted-changes-label")
        yield Static("Hotspots", classes="section-header")
        yield DataTable(id="hotspots-table")
        yield Static("History", classes="section-header")
        yield DataTable(id="history-table")
        yield Static("Recent turns", classes="section-header")
        yield Static("No agent turn summaries yet.", id="recent-turns")

    def on_mount(self) -> None:
        """Initialize data tables."""
        hotspots = self.query_one("#hotspots-table", DataTable)
        hotspots.add_columns("Function", "Time (s)", "Calls")

        history = self.query_one("#history-table", DataTable)
        history.add_columns("#", "Time (s)", "Speedup", "OK")

    def update_state(self, state: OptimizationState) -> None:
        """Refresh all dashboard elements from optimization state."""
        self._current_phase = state.state.name
        # State indicator
        state_icons = {
            AgentState.IDLE: "⏸ IDLE",
            AgentState.THINKING: "💭 THINKING",
            AgentState.RUNNING: "▶ RUNNING",
            AgentState.PROFILING: "📊 PROFILING",
            AgentState.VERIFYING: "✓ VERIFYING",
            AgentState.OPTIMIZING: "🧠 OPTIMIZING",
            AgentState.CONSOLIDATING: "🔗 CONSOLIDATING",
            AgentState.BLOCKED: "BLOCKED",
            AgentState.DONE: "✅ DONE",
            AgentState.ERROR: "❌ ERROR",
        }
        self.query_one("#state-label", Static).update(
            state_icons.get(state.state, "? UNKNOWN")
        )

        # Target info
        self.query_one("#target-label", Static).update(
            f"Target: {state.target}\nObjective: {state.objective}"
        )

        # Timing
        speedup_text = f"{state.speedup:.2f}x" if state.speedup > 1.0 else "—"
        self.query_one("#timing-label", Static).update(
            f"Baseline: {state.baseline_time_s:.4f}s | "
            f"Current: {state.current_time_s:.4f}s | "
            f"Best: {state.best_time_s:.4f}s | "
            f"Speedup: {speedup_text}"
        )

        self.query_one("#accepted-changes-label", Static).update(
            f"Accepted changes: {state.accepted_changes}"
        )

        # Hotspots table
        hotspots_table = self.query_one("#hotspots-table", DataTable)
        hotspots_table.clear()
        for h in state.hotspots[:8]:
            hotspots_table.add_row(
                f"{h.function} ({h.file.split('/')[-1]}:{h.line})",
                f"{h.cumulative_time_s:.4f}",
                str(h.calls),
            )

        # History table
        history_table = self.query_one("#history-table", DataTable)
        history_table.clear()
        for record in state.history[-10:]:
            history_table.add_row(
                str(record.sequence),
                f"{record.wall_time_s:.4f}",
                f"{record.speedup:.2f}x",
                "✓" if record.correct else "✗",
            )

    def update_log(self, text: str, role: str = "system") -> None:
        """Show compact agent/error conclusions without mirroring the full log."""
        if role not in {"agent", "error"}:
            return
        summary = " ".join(line.strip() for line in text.splitlines() if line.strip())
        if not summary:
            return
        # Keep the dashboard useful at a glance; the dialog remains the full record.
        summary = summary[:180] + "..." if len(summary) > 180 else summary
        self._turn_summaries.append((self._current_phase, summary))
        del self._turn_summaries[:-6]
        rendered = "\n".join(
            f"{index}. [{phase}] {message}"
            for index, (phase, message) in enumerate(self._turn_summaries, 1)
        )
        self.query_one("#recent-turns", Static).update(Text(rendered))
