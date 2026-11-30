from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock

from eleos.engine.session import EngineSession
from eleos.engine.setup import SETUP_SYSTEM_PROMPT, SetupAssistant, SetupState
from eleos.llm.client import CompletionResult
from eleos.projects import (
    CommandBenchmark,
    OptimizationMode,
    ProjectInventory,
    ProjectRuntime,
    PlanOverrides,
    SessionGoal,
    SessionDetector,
)
from eleos.shell.runner import RunConfig, RunResult, Runner


def command(*argv: str, label: str = "command") -> dict:
    return {"argv": list(argv), "label": label}


def detector_payload() -> dict:
    build_dir = ".eleos/build/model-plan"
    artifact = f"{build_dir}/app.txt"
    return {
        "target": "app",
        "project_type": "generated application with a custom build graph",
        "mode": "build",
        "goal": "optimize",
        "workload": None,
        "objective": "20% faster",
        "modifiable_roots": ["."],
        "constraints": ["preserve output"],
        "build_inputs": ["workflow.plan"],
        "artifacts": [artifact],
        "validation_steps": [],
        "measurement": {
            "description": "clean generated-app build time",
            "reset_paths": [build_dir],
            "prepare_commands": [],
            "timed_commands": [command(
                sys.executable,
                "-c",
                "from pathlib import Path; p=Path('.eleos/build/model-plan/app.txt'); p.parent.mkdir(parents=True, exist_ok=True); p.write_text('ok')",
                label="build app",
            )],
            "output_command": command(
                sys.executable, "-c", f"print(open('{artifact}').read())", label="probe output"
            ),
            "suggested_repeats": 2,
            "evidence": ["workflow.plan defines the selected app target"],
        },
        "rationale": "Time the clean build and verify the produced output afterward.",
    }


class SessionDetectorTests(unittest.TestCase):
    def test_setup_prompt_keeps_one_session_to_one_goal(self) -> None:
        normalized = " ".join(SETUP_SYSTEM_PROMPT.split())

        self.assertIn("ONE SESSION, ONE GOAL", normalized)
        self.assertIn("Preserve the user's primary requested goal", normalized)
        self.assertIn(
            "Never silently submit a repair contract because an optimization "
            "benchmark cannot yet run",
            normalized,
        )
        self.assertIn("prerequisite repair must be completed in a separate session", normalized)

    def test_contract_commands_reject_powershell_destructive_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["measurement"]["prepare_commands"] = [command(
                "powershell", "-NoProfile", "-Command",
                "Remove-Item -LiteralPath 'cmake-build-relwithdebinfo' -Recurse -Force",
                label="clean build",
            )]
            with self.assertRaisesRegex(ValueError, "destructive shell cleanup"):
                SessionDetector.from_dict(root, payload)

    def test_setup_prompt_defines_repair_completion_assertion_lifecycle(self) -> None:
        normalized = " ".join(SETUP_SYSTEM_PROMPT.split())

        self.assertIn(
            "completion_assertions qualify the nonzero baseline only",
            normalized,
        )
        self.assertIn(
            "Candidate success is instead established by exit code zero",
            normalized,
        )

    def test_setup_prompt_keeps_edit_authority_out_of_llm_inference(self) -> None:
        normalized = " ".join(SETUP_SYSTEM_PROMPT.split())

        self.assertIn(
            "transactional edits are authorized by the harness for the whole "
            "project root",
            normalized,
        )
        self.assertIn("do not infer, narrow, or submit edit permissions", normalized)
        self.assertNotIn("roots Agent may modify", normalized)

    def test_session_title_is_display_only_and_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["title"] = "  Faster   generated app build  "

            detector = SessionDetector.from_dict(root, payload)
            restored = SessionDetector.from_dict(root, detector.as_dict())

            self.assertEqual(detector.title, "Faster generated app build")
            self.assertEqual(restored.title, detector.title)
            self.assertEqual(
                detector.plan.metadata["session_title"], detector.title
            )

    def test_project_type_is_only_a_free_form_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            detector = SessionDetector.from_dict(root, detector_payload())

            self.assertEqual(detector.mode, OptimizationMode.BUILD)
            self.assertEqual(
                detector.plan.metadata["project_type"],
                "generated application with a custom build graph",
            )
            self.assertEqual(detector.plan.measurement_plan.suggested_repeats, 2)
            self.assertEqual(detector.plan.source_files, ())

    def test_repair_goal_accepts_a_non_performance_objective(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "make the reproducer exit cleanly"
            payload["measurement"]["fresh_output_paths"] = [
                ".eleos/build/model-plan/app.txt"
            ]

            detector = SessionDetector.from_dict(root, payload)

            self.assertEqual(detector.goal, SessionGoal.REPAIR)
            self.assertEqual(detector.plan.metadata["session_goal"], "repair")

    def test_generic_numeric_metric_probe_is_part_of_detector_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["measurement"]["metric_command"] = command(
                sys.executable, "-c", "print('4.25')", label="extract stage metric"
            )

            detector = SessionDetector.from_dict(root, payload)

            metric = detector.plan.measurement_plan.metric_command
            self.assertIsNotNone(metric)
            assert metric is not None
            self.assertEqual(metric.label, "extract stage metric")

    def test_reset_path_must_be_owned_by_eleos(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payload = detector_payload()
            payload["measurement"]["reset_paths"] = ["build"]
            with self.assertRaisesRegex(ValueError, "dedicated directories"):
                SessionDetector.from_dict(Path(directory), payload)

    def test_missing_path_executable_is_rejected_during_init(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payload = detector_payload()
            payload["measurement"]["timed_commands"][0]["argv"][0] = (
                "eleos-command-that-does-not-exist"
            )
            with self.assertRaisesRegex(ValueError, "cannot be resolved on PATH"):
                SessionDetector.from_dict(Path(directory), payload)

    def test_missing_external_absolute_executable_is_rejected_during_init(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "project"
            root.mkdir()
            payload = detector_payload()
            missing = (base / "toolchain" / "missing.exe").resolve()
            payload["measurement"]["prepare_commands"] = [command(
                str(missing), "--version", label="missing external tool"
            )]

            with self.assertRaisesRegex(
                ValueError, "external executable does not exist.*missing.exe"
            ):
                SessionDetector.from_dict(root, payload)

    def test_misplaced_measurement_fields_get_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payload = detector_payload()
            payload["timed_commands"] = payload["measurement"].pop("timed_commands")

            with self.assertRaisesRegex(
                ValueError, "timed_commands must be nested under measurement"
            ):
                SessionDetector.from_dict(Path(directory), payload)

    def test_repair_contract_requires_mechanical_stage_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"

            with self.assertRaisesRegex(
                ValueError, "completion_assertions or fresh_output_paths"
            ):
                SessionDetector.from_dict(root, payload)

    def test_repair_output_probe_requires_current_sample_freshness(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["completed"]
            }

            with self.assertRaisesRegex(
                ValueError, "output_command requires fresh_output_paths"
            ):
                SessionDetector.from_dict(root, payload)


class CommandBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_repair_reproducer_preserves_output_probe_after_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "make shutdown complete successfully"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; "
                    "p=Path('.eleos/measurements/repair/result.txt'); "
                    "p.parent.mkdir(parents=True, exist_ok=True); "
                    "p.write_text('semantic-result'); raise SystemExit(9)"
                ),
                label="reproduce shutdown failure",
            )]
            payload["measurement"]["output_command"] = command(
                sys.executable,
                "-c",
                "print(open('.eleos/measurements/repair/result.txt').read())",
                label="read completed semantic result",
            )
            payload["measurement"]["fresh_output_paths"] = [
                ".eleos/measurements/repair"
            ]
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 9)
            self.assertEqual(result.stdout.strip(), "semantic-result")
            self.assertIn("[repair reproducer:", result.stderr)
            self.assertIn(
                "===== timed: reproduce shutdown failure =====",
                result.execution_log,
            )
            self.assertIn("semantic-result", result.execution_log)
            self.assertIn(
                "===== output: read completed semantic result =====",
                result.execution_log,
            )

    async def test_repair_failure_must_satisfy_completion_assertions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                "print('startup-only'); raise SystemExit(9)",
                label="fail before completed work",
            )]
            payload["measurement"]["output_command"] = None
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["completed-work"]
            }
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 86)
            self.assertEqual(result.failure_phase, "completion")
            self.assertIn("stdout does not contain 'completed-work'", result.stderr)

    async def test_repair_success_may_remove_baseline_failure_marker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            state = root / "state.txt"
            state.write_text("broken", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "make the reproduced operation succeed"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; import sys; "
                    "broken=Path('state.txt').read_text()=='broken'; "
                    "print('target-stage-reached'); "
                    "print('failure-marker' if broken else 'success-marker'); "
                    "sys.exit(9 if broken else 0)"
                ),
                label="run stateful reproducer",
            )]
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["target-stage-reached", "failure-marker"]
            }
            payload["measurement"]["output_command"] = command(
                sys.executable,
                "-c",
                (
                    "import sys; text=sys.stdin.read(); "
                    "assert 'target-stage-reached' in text; "
                    "print('semantic-output')"
                ),
                label="summarize current timed output",
            )
            payload["measurement"]["output_command_input"] = "timed_stdout"
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                    stdin=spec.stdin,
                )

            benchmark = CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            )
            baseline = await benchmark.run()
            state.write_text("fixed", encoding="utf-8")
            candidate = await benchmark.run()

            self.assertEqual(baseline.exit_code, 9)
            self.assertEqual(baseline.failure_phase, "timed")
            self.assertEqual(baseline.stdout.strip(), "semantic-output")
            self.assertIn("failure-marker", baseline.execution_log)
            self.assertEqual(candidate.exit_code, 0)
            self.assertIsNone(candidate.failure_phase)
            self.assertEqual(candidate.stdout.strip(), "semantic-output")
            self.assertIn("success-marker", candidate.execution_log)
            self.assertNotIn("stdout does not contain", candidate.stderr)

    async def test_optimize_success_still_requires_completion_assertions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                "print('operation-returned')",
                label="run incomplete operation",
            )]
            payload["measurement"]["output_command"] = None
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["target-stage-reached"]
            }
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 86)
            self.assertEqual(result.failure_phase, "completion")
            self.assertIn(
                "stdout does not contain 'target-stage-reached'",
                result.stderr,
            )

    async def test_output_probe_can_summarize_current_timed_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                "print('completed-work'); raise SystemExit(9)",
                label="complete work then fail",
            )]
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["completed-work"]
            }
            payload["measurement"]["output_command"] = command(
                sys.executable,
                "-c",
                (
                    "import sys; text=sys.stdin.read(); "
                    "print('semantic=complete' if 'completed-work' in text else "
                    "'semantic=incomplete')"
                ),
                label="summarize current timed output",
            )
            payload["measurement"]["output_command_input"] = "timed_stdout"
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                    stdin=spec.stdin,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 9)
            self.assertEqual(result.failure_phase, "timed")
            self.assertEqual(result.stdout.strip(), "semantic=complete")
            self.assertIn("completed-work", result.execution_log)
            self.assertIn("semantic=complete", result.execution_log)

    async def test_repair_failure_cannot_hide_a_missing_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                "print('completed-work'); raise SystemExit(9)",
                label="complete work then fail",
            )]
            payload["measurement"]["output_command"] = None
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["completed-work"]
            }
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 86)
            self.assertEqual(result.failure_phase, "artifact")
            self.assertIn("expected artifacts are missing", result.stderr)

    async def test_external_output_must_change_in_the_current_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "project"
            output_dir = base / "render-output"
            root.mkdir()
            output_dir.mkdir()
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            output = output_dir / "result.txt"
            output.write_text("semantic-result", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable, "-c", "raise SystemExit(9)",
                label="fail without producing output",
            )]
            payload["measurement"]["output_command"] = command(
                sys.executable, "-c", f"print(open({str(output)!r}).read())",
                label="read external semantic output",
            )
            payload["measurement"]["fresh_output_paths"] = [str(output_dir)]
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 86)
            self.assertEqual(result.failure_phase, "output")
            self.assertIn("none of the declared output files", result.stderr)

    async def test_changed_external_output_qualifies_repair_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "project"
            output_dir = base / "render-output"
            root.mkdir()
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            output = output_dir / "result.txt"
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; "
                    f"p=Path({str(output)!r}); p.parent.mkdir(); "
                    "p.write_text('semantic-result'); raise SystemExit(9)"
                ),
                label="produce output then fail",
            )]
            payload["measurement"]["output_command"] = command(
                sys.executable, "-c", f"print(open({str(output)!r}).read())",
                label="read external semantic output",
            )
            payload["measurement"]["fresh_output_paths"] = [str(output_dir)]
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 9)
            self.assertEqual(result.failure_phase, "timed")
            self.assertEqual(result.stdout.strip(), "semantic-result")
            self.assertIn("[output freshness] created or changed", result.stderr)

    async def test_generic_plan_times_commands_and_probes_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            plan = SessionDetector.from_dict(root, detector_payload()).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            benchmark = CommandBenchmark(root, lambda: plan, Runner(), run_config)
            result = await benchmark.run(repeat=2)

            self.assertEqual(result.exit_code, 0)
            self.assertEqual(result.stdout.strip(), "ok")
            self.assertEqual(result.completed_runs, 2)
            self.assertTrue((root / plan.artifacts[0]).exists())

    async def test_metric_probe_drives_samples_and_preserves_external_wall_time(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["measurement"]["timed_commands"][0] = command(
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; "
                    "app=Path('.eleos/build/model-plan/app.txt'); "
                    "app.parent.mkdir(parents=True, exist_ok=True); "
                    "app.write_text('ok'); "
                    "log=Path('.eleos/measurements/sample/run.log'); "
                    "log.parent.mkdir(parents=True, exist_ok=True); "
                    "log.write_text('stage took 4.25 seconds')"
                ),
                label="run real workload",
            )
            payload["measurement"]["metric_command"] = command(
                sys.executable,
                "-c",
                (
                    "import pathlib,re; "
                    "s=pathlib.Path('.eleos/measurements/sample/run.log').read_text(); "
                    "print(re.search(r'stage took ([0-9.]+) seconds',s).group(1))"
                ),
                label="extract stage metric",
            )
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run(repeat=2)

            self.assertEqual(result.stdout.strip(), "ok")
            self.assertEqual(result.wall_time_s, 4.25)
            self.assertEqual(result.all_times, [4.25, 4.25])
            self.assertIsNotNone(result.external_wall_time_s)
            self.assertEqual(len(result.all_external_wall_times), 2)
            self.assertTrue(all(value > 0 for value in result.all_external_wall_times))

    async def test_metric_probe_requires_one_finite_positive_number(self) -> None:
        for value in ("", "0", "-1", "nan", "inf", "1 2", "metric=1"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
                payload = detector_payload()
                payload["measurement"]["metric_command"] = command(
                    sys.executable,
                    "-c",
                    f"print({value!r})",
                    label="extract invalid metric",
                )
                plan = SessionDetector.from_dict(root, payload).plan

                def run_config(spec):
                    return RunConfig(
                        command=list(spec.argv),
                        cwd=str((root / spec.cwd).resolve()),
                        timeout_s=spec.timeout_s,
                    )

                result = await CommandBenchmark(
                    root, lambda: plan, Runner(), run_config
                ).run()

                self.assertEqual(result.exit_code, 86)
                self.assertIn("[metric: extract invalid metric]", result.stderr)

    async def test_reset_path_removes_a_regular_file_before_each_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            artifact = root / payload["artifacts"][0]
            artifact.parent.mkdir(parents=True)
            artifact.write_text("stale", encoding="utf-8")
            payload["measurement"]["reset_paths"] = [payload["artifacts"][0]]
            payload["measurement"]["timed_commands"][0] = command(
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; "
                    "p=Path('.eleos/build/model-plan/app.txt'); "
                    "assert not p.exists(); p.write_text('ok')"
                ),
                label="build app",
            )
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run(repeat=2)

            self.assertEqual(result.exit_code, 0)
            self.assertEqual(result.completed_runs, 2)
            self.assertEqual(artifact.read_text(encoding="utf-8"), "ok")

    async def test_failed_preparation_preserves_actionable_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["measurement"]["prepare_commands"] = [command(
                sys.executable,
                "-c",
                "import sys; print('prepare-out'); print('prepare-err', file=sys.stderr); raise SystemExit(7)",
                label="prepare fixture",
            )]
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 7)
            self.assertEqual(result.failure_phase, "preparation")
            self.assertIn("[preparation: prepare fixture]", result.stderr)
            self.assertIn("argv=", result.stderr)
            self.assertIn("cwd='.'", result.stderr)
            self.assertIn("prepare-out", result.stderr)
            self.assertIn("prepare-err", result.stderr)

    async def test_reset_path_unlinks_symlink_without_deleting_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            build_dir = root / ".eleos/build/model-plan"
            target = build_dir / "kept/sentinel.txt"
            target.parent.mkdir(parents=True)
            target.write_text("keep", encoding="utf-8")
            link = build_dir / "reset-link"
            try:
                link.symlink_to(target.parent, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"symlinks unavailable: {error}")
            payload = detector_payload()
            payload["measurement"]["reset_paths"] = [
                ".eleos/build/model-plan/reset-link"
            ]
            plan = SessionDetector.from_dict(root, payload).plan

            def run_config(spec):
                return RunConfig(
                    command=list(spec.argv),
                    cwd=str((root / spec.cwd).resolve()),
                    timeout_s=spec.timeout_s,
                )

            result = await CommandBenchmark(
                root, lambda: plan, Runner(), run_config
            ).run()

            self.assertEqual(result.exit_code, 0)
            self.assertFalse(link.exists())
            self.assertEqual(target.read_text(encoding="utf-8"), "keep")

    async def test_generic_validation_assertions_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["validation_steps"] = [{
                "command": command(
                    sys.executable,
                    "-c",
                    "print('checks: 3 passed')",
                    label="validate behavior",
                ),
                "purpose": "confirm representative behavior",
                "required": True,
                "allowed_exit_codes": [0],
                "stdout_contains": ["passed"],
                "stdout_regex": [r"checks: [1-9][0-9]* passed"],
            }]
            plan = SessionDetector.from_dict(root, payload).plan
            runtime = ProjectRuntime(ProjectInventory(root).describe(plan))

            results = await runtime.run_tests()

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0][1].exit_code, 0)


class SetupDetectorTests(unittest.IsolatedAsyncioTestCase):
    def test_contract_tool_does_not_expose_modifiable_roots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assistant = SetupAssistant(Path(directory))
            parameters = assistant._contract_submission_tool["function"]["parameters"]

            self.assertNotIn("modifiable_roots", parameters["properties"])
            self.assertNotIn("modifiable_roots", parameters["required"])

    def test_setup_supplies_whole_project_modification_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload.pop("modifiable_roots")
            assistant = SetupAssistant(root)

            result = assistant._execute_tool("submit_session_contract", payload)

            self.assertIn("Accepted session contract", result)
            self.assertIsNotNone(assistant._pending_detector)
            assert assistant._pending_detector is not None
            self.assertEqual(assistant._pending_detector.modifiable_roots, (".",))
            self.assertIn(
                "Modifiable roots: .",
                assistant._render_session_proposal(assistant._pending_detector),
            )

    def test_setup_overrides_legacy_llm_modification_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["modifiable_roots"] = ["src"]
            assistant = SetupAssistant(root)

            result = assistant._execute_tool("submit_session_contract", payload)

            self.assertIn("Accepted session contract", result)
            self.assertIsNotNone(assistant._pending_detector)
            assert assistant._pending_detector is not None
            self.assertEqual(assistant._pending_detector.modifiable_roots, (".",))

    async def test_input_during_init_request_reaches_next_request_without_cancellation(
        self,
    ) -> None:
        class DelayedContractLLM:
            def __init__(self) -> None:
                self.requests: list[dict] = []
                self.started = asyncio.Event()
                self.release = asyncio.Event()
                self.cancelled = False

            async def complete(self, **kwargs):
                self.requests.append(kwargs)
                if len(self.requests) == 1:
                    self.started.set()
                    try:
                        await self.release.wait()
                    except asyncio.CancelledError:
                        self.cancelled = True
                        raise
                return CompletionResult(content=None, tool_calls=[{
                    "id": f"contract-{len(self.requests)}",
                    "name": "submit_session_contract",
                    "arguments": detector_payload(),
                }])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            assistant = SetupAssistant(root)
            llm = DelayedContractLLM()
            assistant.client = llm

            task = asyncio.create_task(assistant.respond("optimize the build"))
            await llm.started.wait()
            assistant.queue_user_context("Only modify the implementation directory.")
            await asyncio.sleep(0)

            self.assertFalse(task.done())
            self.assertFalse(llm.cancelled)
            llm.release.set()
            reply = await asyncio.wait_for(task, timeout=2)

            self.assertIn("SESSION_PROPOSAL", reply.text)
            self.assertFalse(llm.cancelled)
            self.assertEqual(len(llm.requests), 2)
            self.assertIn(
                "Only modify the implementation directory.",
                str(llm.requests[1]["messages"]),
            )

    async def test_input_during_preflight_reopens_contract_after_preflight_finishes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            assistant = SetupAssistant(root)
            accepted = assistant._execute_tool(
                "submit_session_contract", detector_payload()
            )
            self.assertIn("Accepted session contract", accepted)
            assistant._state = SetupState.AWAITING_PREFLIGHT
            started = asyncio.Event()
            release = asyncio.Event()

            async def delayed_preflight(_report, **_kwargs):
                started.set()
                await release.wait()
                return None

            assistant._preflight_detector = delayed_preflight
            assistant.client.complete = AsyncMock(return_value=CompletionResult(
                content=None,
                tool_calls=[{
                    "id": "revised-contract",
                    "name": "submit_session_contract",
                    "arguments": detector_payload(),
                }],
            ))

            task = asyncio.create_task(assistant.run_preflight())
            await started.wait()
            assistant.queue_user_context("The generated artifact must remain relocatable.")
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            release.set()
            reply = await asyncio.wait_for(task, timeout=2)

            self.assertIsNone(reply.config)
            self.assertEqual(assistant.state, SetupState.AWAITING_PREFLIGHT)
            self.assertEqual(assistant.client.complete.await_count, 1)
            self.assertIn(
                "The generated artifact must remain relocatable.",
                str(assistant.client.complete.await_args.kwargs["messages"]),
            )

    async def test_repair_contract_submission_does_not_require_performance_syntax(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "make resource shutdown exit successfully"
            payload["measurement"]["fresh_output_paths"] = [
                ".eleos/build/model-plan/app.txt"
            ]
            assistant = SetupAssistant(root)

            result = assistant._execute_tool("submit_session_contract", payload)

            self.assertIn("accepted", result.lower())
            self.assertIsNotNone(assistant._pending_detector)
            assert assistant._pending_detector is not None
            self.assertEqual(assistant._pending_detector.goal, SessionGoal.REPAIR)

    async def test_repair_preflight_accepts_a_stable_reproduced_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "make shutdown complete successfully"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                "print('completed-work'); raise SystemExit(9)",
                label="reproduce shutdown failure",
            )]
            payload["measurement"]["output_command"] = None
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["completed-work"]
            }
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, payload).plan
            )

            evidence = await assistant._preflight_detector(report)

            self.assertTrue(evidence.expected_failure)
            self.assertEqual(evidence.measurement.exit_code, 9)
            self.assertEqual(evidence.measurement.stdout.strip(), "completed-work")

    async def test_repair_preflight_rejects_a_non_reproducing_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "repair a failure"
            payload["measurement"]["fresh_output_paths"] = [
                ".eleos/build/model-plan/app.txt"
            ]
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, payload).plan
            )

            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                await assistant._preflight_detector(report)

    async def test_repair_preflight_rejects_a_broken_metric_probe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "repair a failure"
            payload["artifacts"] = []
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                "print('target-stage'); raise SystemExit(9)",
                label="reproduce failure",
            )]
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["target-stage"]
            }
            payload["measurement"]["metric_command"] = command(
                sys.executable,
                "-c",
                "print('not-a-number')",
                label="broken metric",
            )
            payload["measurement"]["output_command"] = None
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, payload).plan
            )

            with self.assertRaisesRegex(ValueError, "evidence could not be collected"):
                await assistant._preflight_detector(report)

    async def test_repair_preflight_never_accepts_preparation_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["goal"] = "repair"
            payload["objective"] = "repair the timed reproducer failure"
            payload["artifacts"] = []
            payload["measurement"]["prepare_commands"] = [command(
                sys.executable,
                "-c",
                "raise SystemExit(7)",
                label="broken build",
            )]
            payload["measurement"]["timed_commands"] = [command(
                sys.executable,
                "-c",
                "print('target-stage'); raise SystemExit(9)",
                label="target reproducer",
            )]
            payload["measurement"]["completion_assertions"] = {
                "stdout_contains": ["target-stage"]
            }
            payload["measurement"]["output_command"] = None
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, payload).plan
            )

            with self.assertRaisesRegex(ValueError, "phase=preparation"):
                await assistant._preflight_detector(report)

    async def test_init_shell_can_execute_and_write_outside_project_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "project"
            external = base / "external"
            root.mkdir()
            external.mkdir()
            assistant = SetupAssistant(root)
            command_text = (
                "Set-Content -LiteralPath probe.txt -Value ok; "
                "Get-Content -LiteralPath probe.txt"
                if os.name == "nt"
                else "printf ok > probe.txt; cat probe.txt"
            )

            result = await assistant._execute_tool_async("run_shell", {
                "command": command_text,
                "cwd": str(external),
                "timeout_s": 30,
            })
            payload = json.loads(result)

            self.assertEqual(payload["exit_code"], 0)
            self.assertEqual(payload["stdout"].strip(), "ok")
            self.assertEqual(payload["cwd"], str(external.resolve()))
            self.assertEqual(
                (external / "probe.txt").read_text(encoding="utf-8").strip(),
                "ok",
            )

    async def test_contract_command_runner_executes_exact_command_spec(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assistant = SetupAssistant(root)
            argv = [
                sys.executable,
                "-c",
                (
                    "import os,sys; print(os.getcwd()); "
                    "print(os.environ['ELEOS_PROBE']); print(sys.stdin.read())"
                ),
            ]

            raw = await assistant._execute_tool_async(
                "run_contract_command",
                {"command": {
                    "argv": argv,
                    "cwd": ".",
                    "env": {"ELEOS_PROBE": "exact-env"},
                    "timeout_s": 30,
                    "label": "verify exact command",
                    "stdin": "exact-stdin",
                }},
            )
            result = json.loads(raw)

            self.assertEqual(result["execution"], "exact_contract_runner")
            self.assertEqual(result["verified_command"]["argv"], argv)
            self.assertEqual(result["exit_code"], 0)
            self.assertIn(str(root.resolve()), result["stdout"])
            self.assertIn("exact-env", result["stdout"])
            self.assertIn("exact-stdin", result["stdout"])
            self.assertEqual(result["verified_command"]["stdin"], "exact-stdin")

    async def test_operator_progress_shows_contract_command_and_submit_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            progress = []
            assistant = SetupAssistant(root, progress_callback=progress.append)
            assistant._setup_runner.run = AsyncMock(return_value=RunResult(
                stdout="command start\n" + "x" * 2_000 + "\ncompiler error tail",
                stderr="",
                exit_code=1,
                wall_time_s=2.5,
            ))
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "verify",
                    "name": "run_contract_command",
                    "arguments": {
                        "command": command(
                            sys.executable,
                            "-c",
                            "print('probe')",
                            label="verify command",
                        )
                    },
                }]),
                CompletionResult(content=None, tool_calls=[{
                    "id": "submit",
                    "name": "submit_session_contract",
                    "arguments": detector_payload(),
                }]),
            ])

            reply = await assistant._complete()

            self.assertIn("SESSION_PROPOSAL", reply.text)
            results = [item for item in progress if item.kind == "tool_result"]
            command_result = next(
                item for item in results
                if item.tool_name == "run_contract_command"
            )
            self.assertIn("exit=1", command_result.result_preview)
            self.assertIn("wall_time_s=2.5", command_result.result_preview)
            self.assertIn("compiler error tail", command_result.result_preview)
            self.assertNotIn("x" * 1_000, command_result.result_preview)
            submit_result = next(
                item for item in results
                if item.tool_name == "submit_session_contract"
            )
            self.assertIn("Accepted session contract", submit_result.result_preview)

    async def test_init_bounds_repeated_runner_output_but_keeps_audit_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            assistant = SetupAssistant(root)
            assistant._setup_runner.run = AsyncMock(return_value=RunResult(
                stdout="runner head\n" + "x" * 30_000 + "\nrunner tail",
                stderr="",
                exit_code=0,
                wall_time_s=0.1,
            ))
            probes = [
                CompletionResult(content=None, tool_calls=[{
                    "id": f"verify-{index}",
                    "name": "run_contract_command",
                    "arguments": {
                        "command": command(
                            sys.executable,
                            "-c",
                            "print('probe')",
                            label=f"verify command {index}",
                        )
                    },
                }])
                for index in range(12)
            ]
            assistant.client.complete = AsyncMock(side_effect=[
                *probes,
                CompletionResult(content=None, tool_calls=[{
                    "id": "submit",
                    "name": "submit_session_contract",
                    "arguments": detector_payload(),
                }]),
            ])

            reply = await assistant._complete()

            self.assertIn("SESSION_PROPOSAL", reply.text)
            for call in assistant.client.complete.await_args_list:
                rendered = json.dumps(
                    call.kwargs["messages"],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                self.assertLessEqual(len(rendered), 200_000)
            live_results = [
                message["content"] for message in assistant.messages
                if message.get("role") == "tool"
                and message.get("tool_call_id", "").startswith("verify-")
            ]
            audit_results = [
                message["content"] for message in assistant.transcript()
                if message.get("role") == "tool"
                and message.get("tool_call_id", "").startswith("verify-")
            ]
            self.assertEqual(len(live_results), 12)
            self.assertTrue(all(len(item) <= 8_000 for item in live_results))
            self.assertTrue(all(len(item) > 8_000 for item in audit_results))
            self.assertTrue(all("runner tail" in item for item in live_results))

    async def test_llm_can_use_shell_before_submitting_detector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            shell_command = (
                "Write-Output shell-evidence"
                if os.name == "nt"
                else "printf shell-evidence"
            )
            assistant = SetupAssistant(root)
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "shell-probe",
                    "name": "run_shell",
                    "arguments": {"command": shell_command},
                }]),
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector",
                    "name": "submit_session_detector",
                    "arguments": detector_payload(),
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nUse verified commands."),
            ])

            reply = await assistant.respond("optimize the build")

            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertIn("SESSION_PROPOSAL", reply.text)
            shell_result = next(
                message["content"]
                for message in assistant.messages
                if message.get("tool_call_id") == "shell-probe"
            )
            payload = json.loads(shell_result)
            self.assertEqual(payload["exit_code"], 0)
            self.assertIn("shell-evidence", payload["stdout"])

    async def test_detector_submission_defers_preparation_to_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            marker = root / "prepared.txt"
            payload["measurement"]["prepare_commands"] = [command(
                sys.executable,
                "-c",
                "from pathlib import Path; Path('prepared.txt').write_text('verified')",
                label="materialize preparation evidence",
            )]
            assistant = SetupAssistant(root)
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector",
                    "name": "submit_session_detector",
                    "arguments": payload,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nVerified proposal."),
            ])

            reply = await assistant.respond("optimize the build")

            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertIn("SESSION_PROPOSAL", reply.text)
            self.assertFalse(marker.exists())

            preflight = await assistant.run_preflight()

            self.assertIsNotNone(preflight.config)
            self.assertEqual(marker.read_text(encoding="utf-8"), "verified")

    async def test_failed_preparation_reenters_init_from_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            broken = detector_payload()
            broken["measurement"]["prepare_commands"] = [command(
                sys.executable,
                "-c",
                "import sys; print('probe-out'); print('probe-err', file=sys.stderr); sys.exit(7)",
                label="broken preparation",
            )]
            corrected = detector_payload()
            assistant = SetupAssistant(root)
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "broken-detector",
                    "name": "submit_session_detector",
                    "arguments": broken,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nBroken proposal."),
                CompletionResult(content=None, tool_calls=[{
                    "id": "corrected-detector",
                    "name": "submit_session_detector",
                    "arguments": corrected,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nCorrected proposal."),
            ])

            reply = await assistant.respond("optimize the build")

            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertIn("SESSION_PROPOSAL", reply.text)

            recovered = await assistant.run_preflight()

            self.assertIsNone(recovered.config)
            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertIn(
                "preparation cannot rebuild after declared modifiable build inputs",
                recovered.text,
            )
            self.assertIn("probe-out", recovered.text)
            self.assertIn("probe-err", recovered.text)

            completed = await assistant.run_preflight()
            self.assertIsNotNone(completed.config)

    async def test_preflight_rejects_preparation_that_only_passes_when_up_to_date(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "workflow.plan"
            source.write_text("target app\n", encoding="utf-8")
            stamp = root / "already-built.stamp"
            stamp.write_text("existing artifact\n", encoding="utf-8")
            original_times = source.stat().st_atime_ns, source.stat().st_mtime_ns
            payload = detector_payload()
            payload["measurement"]["prepare_commands"] = [command(
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; import sys; "
                    "source=Path('workflow.plan'); "
                    "stamp=Path('already-built.stamp'); "
                    "up_to_date=stamp.exists() and "
                    "stamp.stat().st_mtime_ns >= source.stat().st_mtime_ns; "
                    "print('up to date' if up_to_date else 'rebuild environment missing'); "
                    "raise SystemExit(0 if up_to_date else 7)"
                ),
                label="incremental preparation",
            )]
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, payload).plan
            )
            ordinary_preparation = await ProjectRuntime(report).run_preparation()
            self.assertEqual(ordinary_preparation.exit_code, 0)

            with self.assertRaisesRegex(
                ValueError,
                "preparation cannot rebuild after declared modifiable build inputs",
            ) as raised:
                await assistant._preflight_detector(report)

            self.assertIn("rebuild environment missing", str(raised.exception))
            self.assertEqual(
                (source.stat().st_atime_ns, source.stat().st_mtime_ns),
                original_times,
            )

    def test_setup_prompt_keeps_user_measurement_scope_binding(self) -> None:
        self.assertIn("performance scope as binding", SETUP_SYSTEM_PROMPT)
        self.assertIn("Never narrow or substitute", SETUP_SYSTEM_PROMPT)
        self.assertIn("intentionally preserved state", SETUP_SYSTEM_PROMPT)
        self.assertIn("asking the user is a valid next action", SETUP_SYSTEM_PROMPT)
        self.assertIn("do not guess merely to force submission", SETUP_SYSTEM_PROMPT)
        self.assertIn(
            "Preparation must remain executable after an Agent edit",
            SETUP_SYSTEM_PROMPT,
        )
        self.assertIn(
            "succeeds only because existing artifacts are already up to date",
            SETUP_SYSTEM_PROMPT,
        )

    def test_setup_rejects_detector_missing_required_reset_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assistant = SetupAssistant(
                root,
                plan_overrides=PlanOverrides(
                    reset_paths=(".eleos/build/fresh",),
                ),
            )

            result = assistant._execute_tool(
                "submit_session_detector", detector_payload()
            )

            self.assertIn("omitted user-required", result)
            self.assertIsNone(assistant._pending_detector)

    def test_setup_accepts_detector_with_required_reset_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = detector_payload()
            payload["measurement"]["reset_paths"] = [".eleos/build/fresh"]
            assistant = SetupAssistant(
                root,
                plan_overrides=PlanOverrides(
                    reset_paths=(".eleos/build/fresh/",),
                ),
            )

            result = assistant._execute_tool("submit_session_detector", payload)

            self.assertIn("Accepted session contract", result)
            self.assertIsNotNone(assistant._pending_detector)

    def test_accepted_detector_cannot_be_replaced_before_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = detector_payload()
            assistant = SetupAssistant(root)

            accepted = assistant._execute_tool("submit_session_detector", payload)
            original = assistant._pending_detector
            replacement = detector_payload()
            replacement["objective"] = "50% faster"
            rejected = assistant._execute_tool(
                "submit_session_detector", replacement
            )

            self.assertIn("Accepted session contract", accepted)
            self.assertIn("already accepted", rejected)
            self.assertIs(assistant._pending_detector, original)

    async def test_setup_keeps_discovery_tools_until_contract_submission(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            progress = []
            assistant = SetupAssistant(root, progress_callback=progress.append)
            exploration = [
                CompletionResult(content=None, tool_calls=[{
                    "id": f"read-{index}",
                    "name": "read_file",
                    "arguments": {"path": "workflow.plan"},
                }])
                for index in range(16)
            ]
            assistant.client.complete = AsyncMock(side_effect=[
                *exploration,
                CompletionResult(content=None, tool_calls=[{
                    "id": "late-read",
                    "name": "read_file",
                    "arguments": {"path": "workflow.plan"},
                }]),
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector",
                    "name": "submit_session_detector",
                    "arguments": detector_payload(),
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nUse the submitted contract."),
            ])

            reply = await assistant.respond("optimize the build")

            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertIn("SESSION_PROPOSAL", reply.text)
            for call in assistant.client.complete.await_args_list:
                tool_names = [
                    tool["function"]["name"] for tool in call.kwargs["tools"]
                ]
                self.assertIn("read_file", tool_names)
                self.assertIn("submit_session_contract", tool_names)
            late_tool_result = next(
                message["content"]
                for message in assistant.messages
                if message.get("tool_call_id") == "late-read"
            )
            self.assertIn("target app", late_tool_result)
            self.assertTrue(any(item.kind == "llm_request" for item in progress))
            self.assertTrue(any(item.kind == "llm_response" for item in progress))
            self.assertTrue(any(item.kind == "tool_call" for item in progress))

    async def test_detector_preflight_rejects_run_varying_measurement_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            script = payload["measurement"]["timed_commands"][0]["argv"][2]
            payload["measurement"]["timed_commands"][0]["argv"][2] = (
                script + "; import time; print(time.time_ns())"
            )
            payload["measurement"]["output_command"] = None
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, payload).plan
            )

            with self.assertRaisesRegex(ValueError, "not deterministic"):
                await assistant._preflight_detector(report)

    async def test_failed_preflight_reenters_init_and_builds_new_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            first = detector_payload()
            second = detector_payload()
            second["rationale"] = "Corrected after executable preflight evidence."
            assistant = SetupAssistant(root)
            assistant._preflight_detector = AsyncMock(
                side_effect=[ValueError("broken launch command"), None]
            )
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector-1",
                    "name": "submit_session_detector",
                    "arguments": first,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nFirst proposal."),
                CompletionResult(content=(
                    "SESSION_PROPOSAL\nI described a correction but forgot to submit it."
                )),
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector-2",
                    "name": "submit_session_detector",
                    "arguments": second,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nCorrected proposal."),
            ])

            await assistant.respond("optimize the build")
            recovered = await assistant.run_preflight()

            self.assertIsNone(recovered.config)
            self.assertIn("broken launch command", recovered.text)
            self.assertIn("Corrected after executable preflight", recovered.text)
            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            recovery_call = assistant.client.complete.await_args_list[2]
            recovery_messages = recovery_call.kwargs["messages"]
            self.assertEqual(
                [message["role"] for message in recovery_messages[:2]],
                ["system", "user"],
            )
            self.assertIn("preflight recovery", recovery_messages[1]["content"])
            self.assertIn("broken launch command", recovery_messages[1]["content"])
            self.assertIn("binding test failure", recovery_messages[1]["content"])
            self.assertIn("literal path", recovery_messages[1]["content"])
            self.assertIn("prepare_commands", recovery_messages[1]["content"])
            self.assertIn(
                "read_file",
                [
                    tool["function"]["name"]
                    for tool in recovery_call.kwargs["tools"]
                ],
            )
            detector_retry_call = assistant.client.complete.await_args_list[3]
            self.assertIn(
                "SESSION_PROPOSAL was ignored",
                detector_retry_call.kwargs["messages"][-1]["content"],
            )
            completed = await assistant.run_preflight()
            self.assertIsNotNone(completed.config)
            self.assertEqual(assistant._preflight_detector.await_count, 2)

    async def test_failed_contract_submission_enters_bounded_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            invalid = detector_payload()
            invalid["build_inputs"] = ["../outside.txt"]
            valid = detector_payload()
            assistant = SetupAssistant(root)
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "invalid-contract",
                    "name": "submit_session_contract",
                    "arguments": invalid,
                }]),
                CompletionResult(content=None, tool_calls=[{
                    "id": "valid-contract",
                    "name": "submit_session_contract",
                    "arguments": valid,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nCorrected proposal."),
            ])

            reply = await assistant.respond("optimize the build")

            self.assertIsNone(reply.config)
            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertEqual(assistant._contract_failures, [])
            recovery_messages = assistant.client.complete.await_args_list[1].kwargs["messages"]
            self.assertIn("contract submission", recovery_messages[1]["content"])
            self.assertIn("build_inputs must stay inside the project", recovery_messages[1]["content"])
            self.assertEqual(assistant.client.complete.await_count, 2)

    async def test_recovery_keeps_tools_until_corrected_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            assistant = SetupAssistant(root)
            assistant._preflight_failures.append("previous executable failure")
            verification = [
                CompletionResult(content=None, tool_calls=[{
                    "id": f"read-{index}",
                    "name": "read_file",
                    "arguments": {"path": "workflow.plan"},
                }])
                for index in range(5)
            ]
            assistant.client.complete = AsyncMock(side_effect=[
                *verification,
                CompletionResult(content=None, tool_calls=[{
                    "id": "final-contract",
                    "name": "submit_session_contract",
                    "arguments": detector_payload(),
                }]),
            ])

            reply = await assistant._complete()

            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertIn("SESSION_PROPOSAL", reply.text)
            self.assertEqual(assistant.client.complete.await_count, 6)
            final_call = assistant.client.complete.await_args_list[-1]
            tool_names = [
                tool["function"]["name"] for tool in final_call.kwargs["tools"]
            ]
            self.assertIn("read_file", tool_names)
            self.assertIn("run_contract_command", tool_names)
            self.assertIn("submit_session_contract", tool_names)

    async def test_initial_init_can_submit_after_extended_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            assistant = SetupAssistant(root)
            exploration = [
                CompletionResult(content=None, tool_calls=[{
                    "id": f"read-{index}",
                    "name": "read_file",
                    "arguments": {"path": "workflow.plan"},
                }])
                for index in range(16)
            ]
            verification = [
                CompletionResult(content=None, tool_calls=[{
                    "id": f"verify-{index}",
                    "name": "run_contract_command",
                    "arguments": {
                        "command": command(
                            sys.executable,
                            "-c",
                            "print('verified')",
                            label="verify final command",
                        )
                    },
                }])
                for index in range(5)
            ]
            assistant._setup_runner.run = AsyncMock(return_value=RunResult(
                stdout="verified\n",
                stderr="",
                exit_code=0,
                wall_time_s=0.01,
            ))
            assistant.client.complete = AsyncMock(side_effect=[
                *exploration,
                *verification,
                CompletionResult(content=None, tool_calls=[{
                    "id": "final-contract",
                    "name": "submit_session_contract",
                    "arguments": detector_payload(),
                }]),
            ])

            reply = await assistant._complete()

            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            self.assertIn("SESSION_PROPOSAL", reply.text)
            self.assertEqual(assistant.client.complete.await_count, 22)
            self.assertEqual(assistant._setup_runner.run.await_count, 5)
            final_call = assistant.client.complete.await_args_list[-1]
            tool_names = [
                tool["function"]["name"] for tool in final_call.kwargs["tools"]
            ]
            self.assertIn("read_file", tool_names)
            self.assertIn("run_contract_command", tool_names)
            self.assertIn("submit_session_contract", tool_names)

    async def test_repeated_preflight_failure_stops_automatic_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            assistant = SetupAssistant(root)
            assistant._preflight_detector = AsyncMock(
                side_effect=[ValueError("same launch failure"), ValueError("same launch failure")]
            )
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector-1",
                    "name": "submit_session_detector",
                    "arguments": payload,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nFirst proposal."),
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector-2",
                    "name": "submit_session_detector",
                    "arguments": payload,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nRetry proposal."),
            ])

            await assistant.respond("optimize the build")
            recovered = await assistant.run_preflight()
            self.assertEqual(assistant.state.name, "AWAITING_PREFLIGHT")
            llm_calls = assistant.client.complete.await_count

            stopped = await assistant.run_preflight()

            self.assertIsNone(stopped.config)
            self.assertEqual(assistant.state.name, "COLLECTING")
            self.assertIn("same failure recurred without new evidence", stopped.text)
            self.assertEqual(assistant.client.complete.await_count, llm_calls)

    async def test_detector_preflight_rejects_a_broken_validation_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            payload["validation_steps"] = [{
                "command": command(
                    sys.executable,
                    "-c",
                    "raise SystemExit(7)",
                    label="broken validation",
                ),
                "purpose": "prove failure is caught before Agent",
                "required": True,
                "allowed_exit_codes": [0],
            }]
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, payload).plan
            )

            with self.assertRaisesRegex(ValueError, "required validation"):
                await assistant._preflight_detector(report)

    async def test_detector_preflight_accepts_short_deterministic_measurement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(
                SessionDetector.from_dict(root, detector_payload()).plan
            )

            evidence = await assistant._preflight_detector(report)

            self.assertEqual(evidence.measurement.exit_code, 0)
            self.assertEqual(evidence.measurement.stdout.strip(), "ok")

    async def test_preflighted_contract_is_passed_to_engine_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "workflow.plan").write_text("target app\n", encoding="utf-8")
            payload = detector_payload()
            assistant = SetupAssistant(root)
            assistant._preflight_detector = AsyncMock()
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector-1",
                    "name": "submit_session_contract",
                    "arguments": payload,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nOptimize app build; run output probe and preserve output."),
            ])

            proposal = await assistant.respond("optimize the build")
            self.assertIsNone(proposal.config)
            preflight = await assistant.run_preflight()

            self.assertIsNotNone(preflight.config)
            assert preflight.config is not None
            self.assertEqual(preflight.config.optimization_mode, OptimizationMode.BUILD)
            self.assertIsNotNone(preflight.config.session_contract)
            assert preflight.config.session_contract is not None
            self.assertIsNotNone(
                preflight.config.session_contract.plan.measurement_plan
            )
            agent = EngineSession(preflight.config)._create_agent()
            self.assertIs(
                agent._session_contract,
                preflight.config.session_contract,
            )
            self.assertEqual(agent._target, "app")


if __name__ == "__main__":
    unittest.main()
