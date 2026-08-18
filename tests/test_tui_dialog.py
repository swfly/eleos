from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual import events
from textual.widgets import RichLog, TextArea

from eleos.ui.dashboard import Dashboard
from eleos.ui.dialog import (
    DialogSubmit,
    DialogZone,
    ObserverSubmit,
    ObserverZone,
    _BoundedRichLog,
)
from eleos.app import EleosApp
from eleos.engine.setup import SetupProgress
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
    async def test_app_logs_provider_failure_detail_under_target_project(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            class UIOnlyApp(EleosApp):
                def on_mount(self) -> None:
                    pass

            app = UIOnlyApp(root)
            async with app.run_test(size=(120, 30)) as pilot:
                app._show_setup_progress(SetupProgress(
                    kind="provider_paused",
                    request_sequence=1,
                    phase="contract discovery",
                    result_chars=1,
                    result_preview="AuthenticationError: invalid API key [REDACTED]",
                ))
                app._show_setup_progress(SetupProgress(
                    kind="provider_post_started",
                    request_sequence=2,
                    phase="provider POST",
                    result_chars=1,
                ))
                app._show_setup_progress(SetupProgress(
                    kind="provider_post_completed",
                    request_sequence=2,
                    phase="provider POST",
                    elapsed_s=1.25,
                    result_chars=1,
                    result_preview="stream",
                    post_elapsed_s=1.25,
                ))
                app._show_setup_progress(SetupProgress(
                    kind="provider_stream_started",
                    request_sequence=2,
                    phase="provider stream",
                    elapsed_s=1.5,
                    result_chars=1,
                    post_elapsed_s=1.25,
                    stream_elapsed_s=0.25,
                ))
                await pilot.pause()

            session_log = root / ".eleos" / "session.log"
            self.assertTrue(session_log.is_file())
            content = session_log.read_text(encoding="utf-8")
            self.assertIn("provider request paused after 1 attempt", content)
            self.assertIn("AuthenticationError: invalid API key [REDACTED]", content)
            self.assertIn("submitting provider POST", content)
            self.assertIn("POST returned a stream in 1.25s", content)
            self.assertIn("first chunk in 1.50s total", content)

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
                self.assertEqual(len(app.query(TextArea)), 2)

    async def test_multiline_composers_insert_newlines_and_submit_complete_text(self) -> None:
        class SubmitHost(_LayoutHost):
            def __init__(self) -> None:
                super().__init__()
                self.agent_submissions = []
                self.observer_submissions = []

            def on_dialog_submit(self, message: DialogSubmit) -> None:
                self.agent_submissions.append(message.value)

            def on_observer_submit(self, message: ObserverSubmit) -> None:
                self.observer_submissions.append(message.value)

        app = SubmitHost()
        async with app.run_test(size=(140, 30)) as pilot:
            agent_input = app.query_one("#dialog-input", TextArea)
            agent_input.text = "first line"
            agent_input.move_cursor((0, len("first line")))
            agent_input.focus()
            await pilot.press("enter")
            agent_input.insert("second line")
            await pilot.press("ctrl+s")
            await pilot.pause()

            observer_input = app.query_one("#observer-input", TextArea)
            observer_input.text = "question one\nquestion two"
            await pilot.click("#observer-send")
            await pilot.pause()

            self.assertEqual(app.agent_submissions, ["first line\nsecond line"])
            self.assertEqual(
                app.observer_submissions,
                ["question one\nquestion two"],
            )
            self.assertEqual(agent_input.text, "")
            self.assertEqual(observer_input.text, "")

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
            class UIOnlyApp(EleosApp):
                def on_mount(self) -> None:
                    pass

            app = UIOnlyApp(Path(directory))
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
                dialog.query_one(TextArea).focus()
                await pilot.pause()
                await pilot._post_mouse_events(
                    [events.MouseScrollDown],
                    widget=dialog.query_one(TextArea),
                    offset=(1, 1),
                    times=3,
                )

                self.assertGreater(log.scroll_y, 0)

    async def test_long_log_keeps_native_scrollbar_mouse_operable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class UIOnlyApp(EleosApp):
                def on_mount(self) -> None:
                    pass

            app = UIOnlyApp(Path(directory))
            async with app.run_test(size=(120, 30)) as pilot:
                dialog = app.query_one(DialogZone)
                dialog._log_file = Path(directory) / "session.log"
                log = dialog.query_one("#dialog-log", RichLog)
                for index in range(2_500):
                    dialog.post_log(f"line {index}")
                await pilot.pause()

                self.assertGreaterEqual(len(log.lines), 2_000)
                self.assertLessEqual(len(log.lines), 2_500)
                scrollbar = log.vertical_scrollbar
                self.assertEqual(scrollbar.size.width, 3)

                log.scroll_home(animate=False)
                await pilot.pause()
                await pilot.click(
                    scrollbar, offset=(0, scrollbar.size.height - 1)
                )
                await pilot.pause()
                self.assertGreater(log.scroll_y, 0)

                log.scroll_home(animate=False)
                await pilot.pause()
                await pilot.mouse_down(scrollbar, offset=(0, 0))
                await pilot._post_mouse_events(
                    [events.MouseMove],
                    widget=scrollbar,
                    offset=(0, scrollbar.size.height - 2),
                    button=1,
                )
                await pilot.mouse_up(
                    scrollbar, offset=(0, scrollbar.size.height - 2)
                )
                await pilot.pause()

                self.assertGreater(log.scroll_y, log.max_scroll_y / 2)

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

    async def test_immediate_append_does_not_undo_user_scroll(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = _DialogHost()
            async with app.run_test(size=(60, 14)) as pilot:
                dialog = app.query_one(DialogZone)
                dialog._log_file = Path(directory) / "session.log"
                log = dialog.query_one(_BoundedRichLog)
                for index in range(40):
                    dialog.post_log(f"line {index}")
                await pilot.pause()

                log.user_scroll_up(page=True)
                position = log.scroll_y
                dialog.post_log("arrived in the same refresh cycle")
                await pilot.pause()

                self.assertFalse(log.follow_tail)
                self.assertEqual(log.scroll_y, position)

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
