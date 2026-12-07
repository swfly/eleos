from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eleos.core.agent import Agent
from eleos.core.session_artifacts import SessionArtifacts, redact_sensitive_text
from eleos.core.transcript import TranscriptRecorder, render_transcript_file
from eleos.core.session_renderer import render_session_html
from eleos.projects import CommandSpec, ExecutionPlan, MeasurementPlan


class SessionArtifactsTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows process liveness regression")
    def test_listing_sessions_preserves_running_windows_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory, subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
            stdin=subprocess.PIPE,
        ) as process:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            artifacts.write_json("checkpoint.json", {"session_id": artifacts.session_id})
            with patch("eleos.core.session_artifacts.os.getpid", return_value=process.pid):
                artifacts.mark_running()

            with patch("eleos.core.session_artifacts.os.kill") as signal_process:
                listed = SessionArtifacts.list_sessions(root)[0]
                signal_process.assert_not_called()
            self.assertTrue(listed["active"])
            self.assertFalse(listed["resumable"])
            self.assertIsNone(process.poll())

            process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0)
            listed = SessionArtifacts.list_sessions(root)[0]
            self.assertFalse(listed["active"])
            self.assertTrue(listed["resumable"])

    def test_archive_can_be_listed_and_reopened_by_stable_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {
                "title": "Repair renderer shutdown",
                "target": "resume-me",
            })
            recorder = TranscriptRecorder(artifacts)
            recorder.record("before_disconnect", {"value": 1})
            artifacts.write_json("checkpoint.json", {
                "schema": 1,
                "session_id": artifacts.session_id,
                "phase": "ready_for_strategy",
            })
            artifacts.mark_running()
            artifacts.finish("error", error="provider disconnected")

            listed = SessionArtifacts.list_sessions(root)
            self.assertEqual(listed[0]["session_id"], artifacts.session_id)
            self.assertEqual(listed[0]["title"], "Repair renderer shutdown")
            self.assertTrue(listed[0]["resumable"])

            resumed = SessionArtifacts.open_for_resume(root, artifacts.session_id)
            self.assertTrue(resumed.is_resumed)
            self.assertEqual(resumed._manifest["resume_count"], 1)
            resumed.mark_running()
            TranscriptRecorder(resumed).record("after_resume", {"value": 2})
            resumed.finish("cancelled")

            transcript = (resumed.session_dir / "transcript.jsonl").read_text(
                encoding="utf-8"
            )
            self.assertIn("before_disconnect", transcript)
            self.assertIn("after_resume", transcript)
            manifest = json.loads(
                (resumed.session_dir / "session.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "cancelled")
            self.assertEqual(manifest["resume_history"][0]["previous_status"], "error")

    def test_completed_archive_cannot_be_resumed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            artifacts.write_json("checkpoint.json", {
                "session_id": artifacts.session_id,
            })
            artifacts.mark_running()
            artifacts.finish("completed")
            with self.assertRaisesRegex(ValueError, "already completed"):
                SessionArtifacts.open_for_resume(root, artifacts.session_id)

    def test_newer_session_owns_latest_while_both_archives_remain_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = SessionArtifacts(root, {"target": "first"})
            first.reset_stream("transcript.jsonl")
            first.append_jsonl("transcript.jsonl", {"session": "first"})

            second = SessionArtifacts(root, {"target": "second"})
            second.reset_stream("transcript.jsonl")
            second.append_jsonl("transcript.jsonl", {"session": "second"})
            first.append_jsonl("transcript.jsonl", {"session": "first-late"})
            first.mark_running()
            first.finish("completed")

            latest_manifest = json.loads(
                (root / ".eleos" / "session.json").read_text(encoding="utf-8")
            )
            self.assertEqual(latest_manifest["session_id"], second.session_id)
            latest_transcript = (
                root / ".eleos" / "transcript.jsonl"
            ).read_text(encoding="utf-8")
            self.assertIn('"session": "second"', latest_transcript)
            self.assertIn(second.session_id, latest_transcript)
            self.assertNotIn("first-late", latest_transcript)
            first_transcript = (
                first.session_dir / "transcript.jsonl"
            ).read_text(encoding="utf-8")
            self.assertIn("first-late", first_transcript)
            first_manifest = json.loads(
                (first.session_dir / "session.json").read_text(encoding="utf-8")
            )
            self.assertEqual(first_manifest["status"], "completed")

    def test_rejects_unowned_artifact_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = SessionArtifacts(Path(directory), {})
            with self.assertRaisesRegex(ValueError, "Unsupported session artifact"):
                artifacts.write_text("../outside", "bad")

    def test_lifecycle_is_single_use_and_error_text_redacts_environment_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = SessionArtifacts(Path(directory), {})
            artifacts.mark_running()
            artifacts.finish("completed")
            with self.assertRaisesRegex(RuntimeError, "cannot start"):
                artifacts.mark_running()

        previous = os.environ.get("ELEOS_TEST_API_KEY")
        os.environ["ELEOS_TEST_API_KEY"] = "session-secret-value"
        try:
            redacted = redact_sensitive_text(
                "provider rejected session-secret-value"
            )
        finally:
            if previous is None:
                os.environ.pop("ELEOS_TEST_API_KEY", None)
            else:
                os.environ["ELEOS_TEST_API_KEY"] = previous
        self.assertEqual(redacted, "provider rejected [REDACTED]")

    def test_structured_transcript_redacts_nested_secrets_and_exports_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = os.environ.get("ELEOS_TEST_API_KEY")
            os.environ["ELEOS_TEST_API_KEY"] = "nested-secret-value"
            try:
                artifacts = SessionArtifacts(Path(directory), {})
                recorder = TranscriptRecorder(artifacts)
                recorder.record("llm_request_start", {
                    "ts": 0.5,
                    "request_id": "branch-1",
                    "state": "branch",
                    "request_sequence": 1,
                })
                recorder.record("llm_request", {
                    "ts": 1.0,
                    "request_id": "branch-1",
                    "actor": "llm",
                    "messages": [{"role": "user", "content": "nested-secret-value"}],
                })
                recorder.record("llm_request_end", {
                    "ts": 1.5,
                    "request_id": "branch-1",
                    "outcome": "complete",
                })
                recorder.record("tool_interaction", {
                    "ts": 2.0,
                    "name": "read_file",
                    "arguments": {"path": "main.py"},
                    "result": "ok",
                })
                exported = recorder.write_markdown({"target": "main.py"})
            finally:
                if previous is None:
                    os.environ.pop("ELEOS_TEST_API_KEY", None)
                else:
                    os.environ["ELEOS_TEST_API_KEY"] = previous

            raw = recorder.path.read_text(encoding="utf-8")
            markdown = exported.read_text(encoding="utf-8")
            self.assertNotIn("nested-secret-value", raw)
            self.assertIn("[REDACTED]", raw)
            self.assertIn("Messages in prompt", markdown)
            self.assertIn("LLM Request `branch-1`", markdown)
            self.assertIn("Tool: `read_file`", markdown)

            standalone = render_transcript_file(recorder.path)
            self.assertEqual(standalone, recorder.path.with_name("conversation.md"))
            self.assertIn("LLM Request `branch-1`", standalone.read_text(encoding="utf-8"))

            session_dir = artifacts.session_dir
            artifacts.mark_running()
            artifacts.write_text("report.md", "# Final result\n\nREPORT_MARKER <safe>\n")
            artifacts.finish("completed")
            html_path = render_session_html(session_dir)
            rendered = html_path.read_text(encoding="utf-8")
            self.assertIn("Conversation timeline", rendered)
            self.assertIn("Final report", rendered)
            self.assertIn("REPORT_MARKER &lt;safe&gt;", rendered)
            self.assertEqual(rendered.count("REPORT_MARKER"), 1)
            self.assertIn("Supporting artifacts", rendered)
            self.assertIn("Prompt sent to LLM", rendered)

    def test_markdown_shows_input_changes_and_points_to_full_tool_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = TranscriptRecorder(SessionArtifacts(Path(directory), {}))
            contract = {"role": "system", "content": "unique contract text"}
            old = {"role": "user", "content": "superseded direction"}
            retained = {"role": "user", "content": "retained evidence text"}
            recorder.record("llm_request", {"messages": [contract, old, retained]})
            recorder.record("llm_response", {
                "content": "inspect a file", "usage": {"prompt_tokens": 123, "cached_prompt_tokens": 93},
            })
            recorder.record("tool_interaction", {"name": "read_file", "result": "x" * 10_000 + "error tail"})
            recorder.record("llm_request", {"messages": [
                contract, retained, {"role": "user", "content": "new direction"},
            ]})
            rendered = recorder.write_markdown().read_text(encoding="utf-8")
            self.assertEqual(rendered.count("unique contract text"), 1)
            self.assertEqual(rendered.count("retained evidence text"), 1)
            self.assertIn("new direction", rendered)
            self.assertIn("added 1 · removed 1", rendered)
            self.assertIn("cached 93", rendered)
            self.assertIn("line 3", rendered)
            self.assertIn("error tail", rendered)
            self.assertNotIn("x" * 500, rendered)
            self.assertIn("x" * 10_000, recorder.path.read_text(encoding="utf-8"))

    def test_legacy_pass_events_render_as_requests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = SessionArtifacts(Path(directory), {})
            recorder = TranscriptRecorder(artifacts)
            recorder.record("llm_pass_start", {
                "pass_id": "strategize-legacy-1",
                "state": "strategize",
                "turn": 0,
            })
            recorder.record("llm_request", {
                "pass_id": "strategize-legacy-1",
                "messages": [{"role": "user", "content": "legacy prompt"}],
            })
            recorder.record("llm_pass_end", {
                "pass_id": "strategize-legacy-1",
                "outcome": "complete",
            })

            markdown = recorder.write_markdown().read_text(encoding="utf-8")
            self.assertIn("LLM Request `strategize-legacy-1`", markdown)
            self.assertIn("legacy prompt", markdown)
            self.assertNotIn("LLM Pass", markdown)

            artifacts.mark_running()
            artifacts.finish("completed")
            rendered = render_session_html(artifacts.session_dir).read_text(
                encoding="utf-8"
            )
            self.assertIn("LLM Request", rendered)
            self.assertIn("legacy prompt", rendered)
            self.assertNotIn("LLM Pass", rendered)


class AgentReportProvenanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_user_finish_writes_report_and_completes_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("print('ok')\n", encoding="utf-8")
            command = CommandSpec(
                (sys.executable, "main.py"), label="run test target"
            )
            plan = ExecutionPlan(
                target="main.py",
                run=command,
                measurement_plan=MeasurementPlan((command,)),
                source_files=("main.py",),
                build_inputs=("main.py",),
                metadata={"project_type": "test fixture"},
            )
            agent = Agent(
                target="main.py",
                objective="100x speedup",
                project_dir=root,
                execution_plan=plan,
            )
            strategy_started = asyncio.Event()

            async def observe() -> bool:
                agent._state.baseline_time_s = 10.0
                agent._state.best_time_s = 1.0
                agent._baseline_samples = [10.0]
                agent._best_samples = [1.0]
                return True

            async def loop(*_args, **_kwargs) -> str | None:
                strategy_started.set()
                await agent._await_rejectable(asyncio.sleep(10))
                return None

            agent._observe = observe
            agent._tool_loop = loop
            task = asyncio.create_task(agent.run())
            await strategy_started.wait()

            agent.request_finish("target already exceeded")
            await asyncio.wait_for(task, timeout=2)

            report = (agent._artifacts.session_dir / "report.md").read_text(
                encoding="utf-8"
            )
            manifest = json.loads(
                (agent._artifacts.session_dir / "session.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertIn("Stopped by user", report)
            self.assertIn("target already exceeded", report)
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(
                manifest["summary"]["finish_reason"], "target already exceeded"
            )

    async def test_two_early_stop_reports_keep_session_archives_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print('ok')\n", encoding="utf-8")
            memory_dir = root / ".eleos"
            memory_dir.mkdir()
            historical = "HISTORICAL_SESSION_MARKER"
            (memory_dir / "log.md").write_text(historical, encoding="utf-8")
            command = CommandSpec(
                (sys.executable, "main.py"), label="run test target"
            )
            plan = ExecutionPlan(
                target="main.py",
                run=command,
                measurement_plan=MeasurementPlan((command,)),
                source_files=("main.py",),
                build_inputs=("main.py",),
                metadata={"project_type": "test fixture"},
            )

            from unittest.mock import AsyncMock
            from eleos.llm import CompletionResult

            first = Agent(
                target="main.py",
                objective="under 10s",
                project_dir=root,
                execution_plan=plan,
            )
            first._complete_with_progress = AsyncMock(
                return_value=CompletionResult(content="Baseline already under 10s.")
            )
            first_id = first._artifacts.session_id
            await first.run()
            first_report = (first._artifacts.session_dir / "report.md").read_text(
                encoding="utf-8"
            )
            self.assertNotIn(historical, first_report)
            self.assertIn("No optimization checkpoints were accepted", first_report)
            self.assertIn(first_id, first_report)

            second = Agent(
                target="main.py",
                objective="under 10s",
                project_dir=root,
                constraints=("preserve stdout",),
                execution_plan=plan,
            )
            second._complete_with_progress = AsyncMock(
                return_value=CompletionResult(content="Baseline already under 10s.")
            )
            second._hypothesis_history.append(
                "- falsified: CURRENT_BRANCH_MARKER"
            )
            await second.run()
            latest_report = (memory_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("Checkpoint Outcomes", latest_report)
            self.assertIn("CURRENT_BRANCH_MARKER", latest_report)
            self.assertNotIn(historical, latest_report)
            latest_preflight = json.loads(
                (memory_dir / "preflight.json").read_text(encoding="utf-8")
            )
            latest_cache_stats = json.loads(
                (memory_dir / "cache-stats.json").read_text(encoding="utf-8")
            )
            self.assertEqual(latest_preflight["session_id"], second._artifacts.session_id)
            self.assertEqual(latest_preflight["constraints"], ["preserve stdout"])
            self.assertIn("## Binding Constraints", latest_report)
            self.assertIn("preserve stdout", latest_report)
            self.assertEqual(latest_cache_stats["session_id"], second._artifacts.session_id)
            observation = json.loads(
                (memory_dir / "benchmark-observations.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            self.assertEqual(observation["session_id"], second._artifacts.session_id)

            sessions = sorted((memory_dir / "sessions").iterdir())
            self.assertEqual(len(sessions), 2)
            for session in sessions:
                manifest = json.loads(
                    (session / "session.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["status"], "completed")
                self.assertTrue(manifest["finished_at"])
                self.assertEqual(
                    set(manifest["artifacts"]),
                    {
                        "benchmark-observations.jsonl",
                        "cache-stats.json",
                        "conversation.md",
                        "preflight.json",
                        "report.md",
                        "transcript.jsonl",
                    },
                )


if __name__ == "__main__":
    unittest.main()
