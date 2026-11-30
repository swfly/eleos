from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from eleos.core.conversation import ToolCall
from eleos.core.session_artifacts import SessionArtifacts
from eleos.core.source_manager import SourceManager
from eleos.core.tools import ToolExecutor, get_tools_for_state
from eleos.projects import (
    CommandSpec,
    DiscoveryReport,
    ExecutionPlan,
    MeasurementPlan,
    ProjectRuntime,
    ValidationPlan,
    ValidationStep,
)
from eleos.shell.runner import RunResult
from eleos.verifier.checker import Checker


class _Runtime:
    def __init__(self, *, outputs_consistent: bool = True) -> None:
        self.repeats: list[int] = []
        self.outputs_consistent = outputs_consistent
        self.plan = SimpleNamespace(
            validation_plan=SimpleNamespace(steps=[]),
        )

    async def run(self, repeat: int = 1) -> RunResult:
        self.repeats.append(repeat)
        return RunResult(
            stdout="ok",
            stderr="",
            exit_code=0,
            wall_time_s=1.0,
            all_times=[1.0] * repeat,
            completed_runs=repeat,
            outputs_consistent=self.outputs_consistent,
        )


class _FailedRuntime(_Runtime):
    async def run(self, repeat: int = 1) -> RunResult:
        self.repeats.append(repeat)
        return RunResult(
            stdout="stdout start\n" + "o" * 2_000 + "\nstdout final error",
            stderr="stderr start\n" + "e" * 4_000 + "\nstderr final error",
            exit_code=1,
            wall_time_s=0.5,
            execution_log=(
                "===== timed: workload =====\n"
                "--- stdout ---\ncomplete workload log\n"
                "--- stderr ---\nshutdown failure\n"
            ),
        )


class _RecordingRunner:
    def __init__(self) -> None:
        self.configs = []

    async def run(self, config):
        self.configs.append(config)
        stdout = "1.0" if config.command == ["metric"] else "ok"
        return RunResult(
            stdout=stdout,
            stderr="",
            exit_code=0,
            wall_time_s=1.0,
        )


class MeasurementPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_trial_timeout_caps_candidate_phases_but_not_preparation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = lambda name: CommandSpec(
                argv=(name,), timeout_s=1_000, label=name
            )
            measurement = MeasurementPlan(
                prepare_commands=(command("prepare"),),
                timed_commands=(command("timed"),),
                metric_command=command("metric"),
                output_command=command("output"),
                observation_commands=(command("observe"),),
            )
            validation = ValidationPlan(steps=(ValidationStep(
                command=command("validate"),
            ),))
            plan = ExecutionPlan(
                target="target",
                run=command("timed"),
                measurement_plan=measurement,
                validation_plan=validation,
            )
            runner = _RecordingRunner()
            runtime = ProjectRuntime(
                DiscoveryReport(root, plan, (), {}), runner=runner
            )
            runtime.set_trial_timeout(25)

            await runtime.run()
            await runtime.profile()
            await runtime.run_tests()

            timeouts = {
                config.command[0]: config.timeout_s for config in runner.configs
            }
            self.assertEqual(timeouts["prepare"], 1_000)
            self.assertEqual(timeouts["timed"], 25)
            self.assertEqual(timeouts["metric"], 25)
            self.assertEqual(timeouts["output"], 25)
            self.assertEqual(timeouts["observe"], 25)
            self.assertEqual(timeouts["validate"], 25)

    async def test_required_only_skips_optional_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = lambda name: CommandSpec(
                argv=(name,), timeout_s=1_000, label=name
            )
            plan = ExecutionPlan(
                target="target",
                run=command("timed"),
                measurement_plan=MeasurementPlan(timed_commands=(command("timed"),)),
                validation_plan=ValidationPlan(steps=(
                    ValidationStep(command=command("required"), required=True),
                    ValidationStep(command=command("optional"), required=False),
                )),
            )
            runner = _RecordingRunner()
            runtime = ProjectRuntime(
                DiscoveryReport(root, plan, (), {}), runner=runner
            )

            results = await runtime.run_tests(required_only=True)

            self.assertEqual([command.argv[0] for command, _ in results], ["required"])
            self.assertEqual(
                [config.command[0] for config in runner.configs], ["required"]
            )

    def test_preflight_execution_log_is_supported_session_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = SessionArtifacts(Path(directory), {})
            path = artifacts.write_text(
                "preflight-execution.log", "full baseline workload output"
            )

            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "full baseline workload output",
            )
            manifest = json.loads(
                (artifacts.session_dir / "session.json").read_text(encoding="utf-8")
            )
            self.assertIn("preflight-execution.log", manifest["artifacts"])

    async def test_model_cannot_override_harness_repeat(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = _Runtime()
            executor = ToolExecutor(
                SourceManager(Path(directory)), runtime, Checker()
            )
            executor.set_measurement_repeat(2)

            result = await executor.execute(ToolCall(
                id="run",
                name="run_target",
                arguments={"repeat": 10},
            ))

            payload = json.loads(result)
            self.assertEqual(runtime.repeats, [2])
            self.assertEqual(payload["configured_repeat"], 2)
            self.assertTrue(payload["measurement_usable"])

            run_tool = next(
                tool for tool in get_tools_for_state("branch")
                if tool["function"]["name"] == "run_target"
            )
            self.assertNotIn(
                "repeat", run_tool["function"]["parameters"]["properties"]
            )

    async def test_invalid_run_marks_timing_unusable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = _Runtime(outputs_consistent=False)
            executor = ToolExecutor(
                SourceManager(Path(directory)), runtime, Checker()
            )

            result = await executor.execute(ToolCall(
                id="run", name="run_target", arguments={}
            ))

            payload = json.loads(result)
            self.assertFalse(payload["verification_passed"])
            self.assertFalse(payload["measurement_usable"])
            self.assertIn("ignore all timing", payload["measurement_rejected_reason"])

    async def test_failed_run_returns_short_tail_and_persists_full_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = _FailedRuntime()
            artifacts = SessionArtifacts(root, {})
            executor = ToolExecutor(
                SourceManager(root),
                runtime,
                Checker(),
                session_artifacts=artifacts,
            )

            result = await executor.execute(ToolCall(
                id="run", name="run_target", arguments={}
            ))

            payload = json.loads(result)
            inline = payload["stdout"] + payload["stderr"]
            self.assertLessEqual(len(inline), 2_000)
            self.assertIn("stdout start", payload["stdout"])
            self.assertIn("stdout final error", payload["stdout"])
            self.assertIn("stderr start", payload["stderr"])
            self.assertIn("stderr final error", payload["stderr"])
            self.assertIn("read full log", inline)
            self.assertIn("complete workload log", payload["execution"])

            stdout_path = root / payload["full_output"]["stdout"]
            stderr_path = root / payload["full_output"]["stderr"]
            execution_path = root / payload["full_output"]["execution"]
            self.assertEqual(
                stdout_path.read_text(encoding="utf-8"),
                "stdout start\n" + "o" * 2_000 + "\nstdout final error",
            )
            self.assertEqual(
                stderr_path.read_text(encoding="utf-8"),
                "stderr start\n" + "e" * 4_000 + "\nstderr final error",
            )
            self.assertIn(
                "complete workload log",
                execution_path.read_text(encoding="utf-8"),
            )
            manifest = json.loads(
                (artifacts.session_dir / "session.json").read_text(encoding="utf-8")
            )
            self.assertIn("runs/run-0001.stdout.log", manifest["artifacts"])
            self.assertIn("runs/run-0001.stderr.log", manifest["artifacts"])
            self.assertIn("runs/run-0001.execution.log", manifest["artifacts"])


if __name__ == "__main__":
    unittest.main()
