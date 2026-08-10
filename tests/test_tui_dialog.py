from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual import events
from textual.widgets import Input, RichLog

from eleos.ui.dashboard import Dashboard
from eleos.ui.dialog import DialogZone, ObserverZone
from eleos.messages import AgentState, OptimizationState


class _DialogHost(App):
    def compose(self) -> ComposeResult:
        yield DialogZone(id="dialog")


class _LayoutHost(App):
    CSS = """
    Screen { layout: horizontal; }
    Horizontal { width: 100%; height: 100%; }
    """

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield DialogZone(id="dialog")
            yield ObserverZone(id="observer")
            yield Dashboard(id="dashboard")


class DialogBehaviorTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_and_observer_are_independent_conversations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = _LayoutHost()
            async with app.run_test(size=(140, 30)) as pilot:
                dialog = app.query_one(DialogZone)
                observer = app.query_one(ObserverZone)
                dialog._log_file = Path(directory) / "session.log"
                observer._log_file = Path(directory) / "observer.log"

                dialog.post_log("worker selected direction", role="agent")
                observer.post_log("direction means the build path changed")
                await pilot.pause()

                agent_log = dialog.query_one("#dialog-log", RichLog)
                observer_log = observer.query_one("#observer-log", RichLog)
                agent_text = "\n".join(
                    agent_log.render_line(line).text
                    for line in range(agent_log.size.height)
                )
                observer_text = "\n".join(
                    observer_log.render_line(line).text
                    for line in range(observer_log.size.height)
                )
                self.assertIn("worker selected direction", agent_text)
                self.assertNotIn("direction means", agent_text)
                self.assertIn("direction means", observer_text)
                self.assertNotIn("worker selected", observer_text)
                self.assertEqual(len(app.query(Input)), 2)

    async def test_observer_append_preserves_its_scrolled_view(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = _LayoutHost()
            async with app.run_test(size=(140, 22)) as pilot:
                observer = app.query_one(ObserverZone)
                observer._log_file = Path(directory) / "observer.log"
                log = observer.query_one("#observer-log", RichLog)
                for index in range(50):
                    observer.post_log(f"observer line {index}")
                await pilot.pause()
                log.scroll_home(animate=False)
                await pilot.pause()
                position = log.scroll_y

                observer.post_log("new observer tail")
                await pilot.pause()

                self.assertEqual(log.scroll_y, position)
                self.assertFalse(log.show_horizontal_scrollbar)
                self.assertEqual(log.max_scroll_x, 0)

    async def test_mouse_wheel_scrolls_the_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = _DialogHost()
            async with app.run_test(size=(60, 14)) as pilot:
                dialog = app.query_one(DialogZone)
                dialog._log_file = Path(directory) / "session.log"
                log = dialog.query_one(RichLog)
                for index in range(80):
                    dialog.post_log(f"line {index}")
                await pilot.pause()

                self.assertGreater(log.max_scroll_y, 0)
                self.assertTrue(log.show_vertical_scrollbar)
                log.scroll_home(animate=False)
                await pilot.pause()
                await pilot._post_mouse_events(
                    [events.MouseScrollDown], widget=log, offset=(1, 1), times=3
                )

                self.assertGreater(log.scroll_y, 0)

                log.scroll_home(animate=False)
                dialog.query_one(Input).focus()
                await pilot.pause()
                await pilot._post_mouse_events(
                    [events.MouseScrollDown],
                    widget=dialog.query_one(Input),
                    offset=(1, 1),
                    times=3,
                )

                self.assertGreater(log.scroll_y, 0)

    async def test_log_append_preserves_view_when_user_scrolled_up(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = _DialogHost()
            async with app.run_test(size=(60, 14)) as pilot:
                dialog = app.query_one(DialogZone)
                dialog._log_file = Path(directory) / "session.log"
                log = dialog.query_one(RichLog)
                for index in range(40):
                    dialog.post_log(f"line {index}")
                await pilot.pause()
                self.assertTrue(log.is_vertical_scroll_end)
                log.scroll_home(animate=False)
                await pilot.pause()
                position = log.scroll_y

                dialog.post_log("new tail line")
                await pilot.pause()

                self.assertEqual(log.scroll_y, position)
                self.assertFalse(log.show_horizontal_scrollbar)
                self.assertEqual(log.max_scroll_x, 0)

    async def test_dialog_uses_more_width_than_dashboard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = _LayoutHost()
            async with app.run_test(size=(120, 30)) as pilot:
                dialog = app.query_one(DialogZone)
                dialog._log_file = Path(directory) / "session.log"
                await pilot.pause()

                self.assertGreater(
                    dialog.size.width, app.query_one(Dashboard).size.width
                )

    async def test_dashboard_keeps_compact_turn_summaries(self) -> None:
        app = _LayoutHost()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            dashboard = app.query_one(Dashboard)
            dashboard.update_state(OptimizationState(state=AgentState.OPTIMIZING))
            for index in range(8):
                dashboard.update_log(
                    f"Selected direction for branch verification: direction {index}",
                    role="agent",
                )
            await pilot.pause()

            recent = app.query_one("#recent-turns")
            rendered = "\n".join(
                recent.render_line(line).text for line in range(recent.size.height)
            )
            self.assertIn("direction 2", rendered)
            self.assertNotIn("direction 0", rendered)
            self.assertIn("OPTIMIZING", rendered)
