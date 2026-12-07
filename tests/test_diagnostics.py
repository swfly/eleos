from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

from eleos.core.conversation import ToolCall
from eleos.core.diagnostics import DiagnosticToolbox
from eleos.core.session_artifacts import SessionArtifacts, redact_sensitive_value
from eleos.core.source_manager import SourceManager
from eleos.core.tools import ToolExecutor, get_tools_for_state
from eleos.shell.runner import RunResult
from eleos.verifier.checker import Checker


class _Runtime:
    def __init__(self) -> None:
        self.calls = 0

    async def run(self, repeat: int = 1) -> RunResult:
        self.calls += 1
        await asyncio.sleep(0.03)
        return RunResult(
            stdout="subject output",
            stderr="subject failed",
            exit_code=9,
            wall_time_s=0.03,
            failure_phase="timed",
            execution_log="full subject execution evidence",
        )


class DiagnosticToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_experiment_shared_command_defaults_and_checked_step_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "probe").mkdir()
            manager = SourceManager(root)
            manager.begin_branch("measure")
            executor = ToolExecutor(manager, _Runtime(), Checker(), session_artifacts=SessionArtifacts(root, {}))
            step = {"command": {"argv": [sys.executable, "-c", "from pathlib import Path; print(Path.cwd().name)"]},
                    "assertions": {"stdout_contains": ["probe"]}}
            args = {"action": "experiment", "probe": step, "cwd": str(root / "probe"), "timeout_s": 15,
                    "steps": [{"command": {**step["command"], "cwd": ".", "timeout_s": 5},
                               "assertions": {"stdout_contains": [root.name]}}]}
            result = json.loads(await executor.execute(ToolCall("checked", "run_diagnostic", args)))
            self.assertEqual(result["probe"]["status"], "passed")
            self.assertEqual(result["steps"][0]["status"], "passed")
            args["probe"] = {"command": step["command"]}
            self.assertIn("probe requires", await executor.execute(ToolCall("unchecked", "run_diagnostic", args)))
            manager.end_branch()

    async def test_experiment_requires_current_runtime_marker_and_fresh_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            toolbox = DiagnosticToolbox(root, _Runtime(), artifacts)
            source = root / "sample.py"
            marker = root / "stats.json"
            marker.write_text("previous sample", encoding="utf-8")
            source.write_text("MARKER = 'current scan stats v2'\n", encoding="utf-8")
            probe = {
                "command": {"argv": [sys.executable, "sample.py"], "label": "runtime marker"},
                "assertions": {"stdout_contains": ["current scan stats v2"]},
                "fresh_output_paths": ["stats.json"],
            }
            steps = [
                {"command": {"argv": [
                    sys.executable, "-c",
                    f"from pathlib import Path; Path('{name}').touch()",
                ], "label": name}}
                for name in ("compact-on", "compact-off")
            ]

            failed = json.loads(await toolbox.run_experiment(probe, steps))
            self.assertEqual(failed["probe"]["status"], "failed")
            self.assertEqual(failed["probe"]["exit_code"], 0)
            self.assertIn("stdout does not contain", failed["probe"]["failures"][0])
            self.assertEqual([step["status"] for step in failed["steps"]], ["skipped", "skipped"])
            self.assertFalse(any((root / name).exists() for name in ("compact-on", "compact-off")))

            source.write_text("print('current scan stats v2')\n", encoding="utf-8")
            stale = json.loads(await toolbox.run_experiment(probe, steps))
            self.assertEqual(stale["probe"]["status"], "failed")
            self.assertEqual(stale["probe"]["failures"], ["no declared output file was created or changed"])
            stale_log = root / stale["probe"]["execution_log"]
            self.assertIn("current scan stats v2", stale_log.read_text(encoding="utf-8"))
            self.assertFalse(any((root / name).exists() for name in ("compact-on", "compact-off")))

            source.write_text(
                "from pathlib import Path\n"
                "Path('stats.json').write_text('fresh run')\n"
                "print('current scan stats v2')\n",
                encoding="utf-8",
            )
            reopened = DiagnosticToolbox(root, _Runtime(), artifacts)
            passed = json.loads(await reopened.run_experiment(probe, steps))
            self.assertEqual(passed["probe"]["check_id"], failed["probe"]["check_id"])
            self.assertEqual(passed["probe"]["status"], "passed")
            self.assertEqual([step["status"] for step in passed["steps"]], ["passed", "passed"])
            self.assertTrue(all((root / name).is_file() for name in ("compact-on", "compact-off")))
            self.assertNotEqual(root / passed["probe"]["execution_log"], stale_log)
            self.assertFalse(passed["acceptance_evidence"])

    async def test_counter_permission_failure_skips_long_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            toolbox = DiagnosticToolbox(root, _Runtime())
            probe = {
                "command": {"argv": [
                    sys.executable, "-c",
                    "import sys; print('ERR_NVGPUCTRPERM', file=sys.stderr); sys.exit(9)",
                ]},
                "assertions": {"stdout_contains": ["captured counters"]},
            }
            capture = {"command": {"argv": [
                sys.executable, "-c", "from pathlib import Path; Path('capture').touch()",
            ]}}

            failed = json.loads(await toolbox.run_experiment(probe, [capture]))
            self.assertEqual(failed["probe"]["status"], "failed")
            self.assertEqual(failed["probe"]["exit_code"], 9)
            self.assertIn("ERR_NVGPUCTRPERM", failed["probe"]["stderr_tail"])
            self.assertEqual(failed["steps"][0]["status"], "skipped")
            self.assertFalse((root / "capture").exists())

    async def test_inventory_is_exposed_in_strategy_and_branch_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            toolbox = DiagnosticToolbox(Path(directory), _Runtime())
            payload = json.loads(toolbox.list())

            self.assertTrue(payload["diagnostic_only"])
            self.assertTrue(payload["platform"]["system"])
            self.assertTrue(payload["tools"])
            self.assertTrue(all("capabilities" in item for item in payload["tools"]))
            self.assertTrue(Path(payload["diagnostic_dir"]).is_dir())

            strategy = {
                tool["function"]["name"] for tool in get_tools_for_state("strategize")
            }
            branch = {
                tool["function"]["name"] for tool in get_tools_for_state("branch")
            }
            consolidate = {
                tool["function"]["name"] for tool in get_tools_for_state("consolidate")
            }
            self.assertIn("run_diagnostic", strategy)
            self.assertIn("run_diagnostic", branch)
            self.assertNotIn("run_diagnostic", consolidate)

    async def test_command_output_and_generated_files_are_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            runtime = _Runtime()
            executor = ToolExecutor(
                SourceManager(root), runtime, Checker(),
                session_artifacts=artifacts,
            )
            executor._run_target_called = True
            executor._last_run_valid = True
            diagnostic_dir = artifacts.session_dir / "diagnostics"
            generated = diagnostic_dir / "crash.dmp"
            script = (
                "import pathlib,sys; "
                "pathlib.Path(sys.argv[1]).write_bytes(b'dump'); "
                "print('diagnostic stdout'); "
                "print('diagnostic stderr', file=sys.stderr)"
            )

            result = await executor.execute(ToolCall(
                id="diagnostic",
                name="run_diagnostic",
                arguments={
                    "action": "run",
                    "tool": sys.executable,
                    "args": ["-c", script, str(generated)],
                    "timeout_s": 30,
                },
            ))
            payload = json.loads(result)

            self.assertEqual(payload["exit_code"], 0)
            self.assertTrue(payload["diagnostic_only"])
            self.assertFalse(payload["acceptance_evidence"])
            self.assertFalse(payload["verification_changed"])
            self.assertIn("diagnostic stdout", payload["stdout"])
            self.assertIn("diagnostic stderr", payload["stderr"])
            self.assertIn(
                str(generated.relative_to(root)).replace("\\", "/"),
                payload["generated_artifacts"],
            )
            self.assertTrue(executor._run_target_called)
            self.assertTrue(executor._last_run_valid)
            self.assertEqual(runtime.calls, 0)

            for path in payload["full_output"].values():
                self.assertTrue((root / path).is_file())
            manifest = json.loads(
                (artifacts.session_dir / "session.json").read_text(encoding="utf-8")
            )
            self.assertIn("diagnostics/crash.dmp", manifest["artifacts"])
            self.assertIn(
                "diagnostics/diagnostic-0001.execution.log",
                manifest["artifacts"],
            )

    async def test_observer_can_wrap_one_diagnostic_target_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            runtime = _Runtime()
            executor = ToolExecutor(
                SourceManager(root), runtime, Checker(),
                session_artifacts=artifacts,
            )
            script = "import time; time.sleep(0.12); print('observer complete')"

            result = await executor.execute(ToolCall(
                id="observer",
                name="run_diagnostic",
                arguments={
                    "action": "run",
                    "tool": sys.executable,
                    "args": ["-c", script],
                    "observe_target": True,
                    "startup_delay_s": 0.01,
                    "post_target_grace_s": 1.0,
                    "timeout_s": 10,
                },
            ))
            payload = json.loads(result)

            self.assertEqual(runtime.calls, 1)
            self.assertEqual(payload["exit_code"], 0)
            self.assertEqual(payload["subject"]["exit_code"], 9)
            self.assertEqual(payload["subject"]["failure_phase"], "timed")
            self.assertTrue(payload["subject"]["diagnostic_only"])
            self.assertFalse(executor._run_target_called)
            self.assertIsNone(executor._last_run_valid)
            subject_log = root / payload["full_output"]["subject"]
            self.assertIn(
                "full subject execution evidence",
                subject_log.read_text(encoding="utf-8"),
            )

    async def test_observer_start_failure_does_not_run_expensive_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = _Runtime()
            toolbox = DiagnosticToolbox(Path(directory), runtime)

            payload = json.loads(await toolbox.run(
                tool=sys.executable,
                args=["-c", "raise SystemExit(7)"],
                timeout_s=10,
                observe_target=True,
                startup_delay_s=0.5,
            ))

            self.assertEqual(payload["exit_code"], 7)
            self.assertNotIn("subject", payload)
            self.assertEqual(runtime.calls, 0)

    async def test_invalid_arguments_return_structured_tool_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executor = ToolExecutor(
                SourceManager(Path(directory)), _Runtime(), Checker()
            )
            result = await executor.execute(ToolCall(
                id="bad",
                name="run_diagnostic",
                arguments={"action": "run", "tool": sys.executable, "args": "-V"},
            ))

            self.assertTrue(result.startswith("Error: [invalid_argument_type]"))

    async def test_timeout_terminates_diagnostic_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "late-write"
            toolbox = DiagnosticToolbox(root, _Runtime())
            script = (
                "import pathlib,sys,time; time.sleep(2); "
                "pathlib.Path(sys.argv[1]).write_text('bad')"
            )

            payload = json.loads(await toolbox.run(
                tool=sys.executable,
                args=["-c", script, str(marker)],
                timeout_s=1,
            ))
            await asyncio.sleep(1.2)

            self.assertTrue(payload["timed_out"])
            self.assertFalse(marker.exists())

    async def test_output_is_bounded_and_environment_secrets_are_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            toolbox = DiagnosticToolbox(root, _Runtime(), artifacts)
            secret = "diagnostic-secret-value"
            script = (
                "import os,sys; print(os.environ['TEST_DIAGNOSTIC_API_KEY']); "
                "print('o' * 3000); print('e' * 3000, file=sys.stderr)"
            )

            payload = json.loads(await toolbox.run(
                tool=sys.executable,
                args=["-c", script],
                env={"TEST_DIAGNOSTIC_API_KEY": secret},
                timeout_s=10,
            ))

            inline = payload["stdout"] + payload["stderr"]
            self.assertLessEqual(len(inline), 2_000)
            self.assertNotIn(secret, inline)
            self.assertIn("[REDACTED]", inline)
            for path in payload["full_output"].values():
                self.assertNotIn(secret, (root / path).read_text(encoding="utf-8"))


class DiagnosticArtifactTests(unittest.TestCase):
    def test_structured_env_override_redacts_credential_like_keys(self) -> None:
        payload = redact_sensitive_value({
            "env": {
                "ORDINARY_SETTING": "visible",
                "NEW_SERVICE_TOKEN": "never-persist-this",
            },
            "usage": {"prompt_tokens": 123, "completion_tokens": 45},
        })

        self.assertEqual(payload["env"]["ORDINARY_SETTING"], "visible")
        self.assertEqual(payload["env"]["NEW_SERVICE_TOKEN"], "[REDACTED]")
        self.assertEqual(payload["usage"]["prompt_tokens"], 123)

    def test_external_file_cannot_be_registered_as_session_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            external = root / "outside.dmp"
            external.write_bytes(b"dump")

            with self.assertRaisesRegex(ValueError, "escapes"):
                artifacts.record_session_file(external)


if __name__ == "__main__":
    unittest.main()
