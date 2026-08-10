from __future__ import annotations

import html
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from textual.app import App
from textual.widgets import Button, DataTable, Label

from eleos.app import EleosApp
from eleos.core.session_artifacts import SessionArtifacts
from eleos.ui.session_picker import SessionPicker, _NEW_SESSION


class TUISessionPickerTests(unittest.TestCase):
    def _resumable_archive(self, root: Path) -> SessionArtifacts:
        artifacts = SessionArtifacts(root, {"title": "Repair renderer shutdown"})
        artifacts.write_json("checkpoint.json", {
            "schema": 1,
            "session_id": artifacts.session_id,
            "phase": "ready_for_strategy",
        })
        artifacts.mark_running()
        artifacts.finish("cancelled")
        return artifacts

    def test_tui_startup_opens_picker_for_resumable_archives(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archived = self._resumable_archive(root)
            app = EleosApp(root)

            with patch.object(app, "push_screen") as push_screen:
                app.on_mount()

            picker = push_screen.call_args.args[0]
            self.assertIsInstance(picker, SessionPicker)
            self.assertEqual(picker._sessions[0]["session_id"], archived.session_id)
            self.assertEqual(
                picker._sessions[0]["title"], "Repair renderer shutdown"
            )

    def test_tui_picker_lists_completed_archives_but_only_resumes_checkpoints(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            resumable = self._resumable_archive(root)
            completed = SessionArtifacts(root, {"title": "Completed optimization"})
            completed.write_json("checkpoint.json", {
                "schema": 1,
                "session_id": completed.session_id,
                "phase": "ready_for_strategy",
            })
            completed.mark_running()
            completed.finish("completed")
            app = EleosApp(root)

            with patch.object(app, "push_screen") as push_screen:
                app.on_mount()

            picker = push_screen.call_args.args[0]
            self.assertEqual(len(picker._sessions), 2)
            by_id = {
                item["session_id"]: item for item in picker._sessions
            }
            self.assertTrue(by_id[resumable.session_id]["resumable"])
            self.assertFalse(by_id[completed.session_id]["resumable"])

    def test_picker_choice_routes_to_resume_or_new_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = EleosApp(Path(directory))
            with patch.object(app, "_start_conversation") as start:
                app._session_selected("session-id")
                self.assertEqual(app._resume_session, "session-id")
                self.assertIsNone(app._setup)
                start.assert_called_once_with()

            app = EleosApp(Path(directory))
            with patch.object(app, "_start_conversation") as start:
                app._session_selected(_NEW_SESSION)
                self.assertIsNone(app._resume_session)
                self.assertIsNotNone(app._setup)
                start.assert_called_once_with()


class SessionPickerRenderTests(unittest.IsolatedAsyncioTestCase):
    async def test_picker_mounts_and_new_session_button_dismisses(self) -> None:
        sessions = [
            {
                "session_id": f"session-{index}",
                "title": title,
                "status": "completed" if index == 2 else "cancelled",
                "started_at": f"2026-07-2{index}T12:00:00Z",
                "resumable": index != 2,
            }
            for index, title in enumerate((
                "Repair renderer shutdown",
                "Optimize incremental build",
                "Completed profiling experiment",
                "Accelerate runtime workload",
            ), 1)
        ]

        class Host(App):
            selection: str | None = None

            def on_mount(self) -> None:
                self.push_screen(
                    SessionPicker(sessions),
                    lambda result: setattr(self, "selection", result),
                )

        host = Host()
        async with host.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            self.assertIsInstance(host.screen, SessionPicker)
            self.assertEqual(
                host.screen.query_one("#session-options", DataTable).row_count,
                4,
            )
            title = host.screen.query_one("#session-picker-title", Label)
            self.assertIn("(4)", str(title.render()))
            table = host.screen.query_one("#session-options", DataTable)
            rendered = [
                str(cell)
                for row in table.ordered_rows
                for cell in table.get_row(row.key)
            ]
            for session in sessions:
                self.assertTrue(any(
                    session["title"] in row for row in rendered
                ))
            resume = host.screen.query_one("#resume-session", Button)
            self.assertFalse(resume.disabled)
            table.move_cursor(row=1)
            await pilot.pause()
            self.assertTrue(resume.disabled)
            await pilot.click("#new-session")
            await pilot.pause()
            self.assertEqual(host.selection, _NEW_SESSION)

    async def test_real_app_layout_does_not_collapse_session_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(3):
                artifacts = SessionArtifacts(root, {
                    "title": f"Visible archive title {index}",
                })
                artifacts.write_json("checkpoint.json", {
                    "schema": 1,
                    "session_id": artifacts.session_id,
                    "phase": "ready_for_strategy",
                })
                artifacts.mark_running()
                artifacts.finish("cancelled")

            app = EleosApp(root)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                options = app.screen.query_one("#session-options")
                self.assertGreaterEqual(options.content_region.height, 3)
                screenshot = app.export_screenshot()
                visible_text = html.unescape(
                    re.sub(r"<[^>]+>", "", screenshot)
                ).replace("\u00a0", " ")
                self.assertIn("Session archives (3)", visible_text)
                for index in range(3):
                    self.assertIn(f"Visible archive title {index}", visible_text)


if __name__ == "__main__":
    unittest.main()
