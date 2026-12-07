from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from eleos.core.agent import Agent
from eleos.core.benchmark import BenchmarkGate
from eleos.core.conversation import Conversation, ToolCall
from eleos.core.session_artifacts import SessionArtifacts
from eleos.core.tools import ToolExecutor
from eleos.core.source_manager import SourceManager
from eleos.llm.client import CompletionResult
from eleos.messages import OptimizationState
from eleos.projects import (
    CommandSpec,
    ExecutionPlan,
    MeasurementPlan,
    OptimizationMode,
    SessionContract,
    SessionGoal,
    ValidationPlan,
    ValidationStep,
)
from eleos.shell.runner import RunResult


class _StateTimingExecutor(ToolExecutor):
    def __init__(
        self,
        source: Path,
        reference_samples: list[float],
        candidate_samples: list[float],
        fail_variant: str | None = None,
    ) -> None:
        self.source = source
        self.reference_samples = reference_samples
        self.candidate_samples = candidate_samples
        self.fail_variant = fail_variant
        self.states: list[str] = []
        self._last_run_result: RunResult | None = None
        self._last_run_valid: bool | None = None
        self._run_target_called = False
        self._measurement_repeat = 1
        self._run_sequence = 0
        self._record_measurement = None

    def _invalidate_verification(self) -> None:
        self._run_target_called = False
        self._last_run_valid = None
        self._last_run_result = None

    async def _verify_target(self, repeat: int, observation: dict) -> str:
        state = self.source.read_text(encoding="utf-8").strip()
        variant = "reference" if state == "old" else "candidate"
        self.states.append(state)
        samples = (
            self.reference_samples
            if variant == "reference"
            else self.candidate_samples
        )[:repeat]
        failed = variant == self.fail_variant
        self._last_run_result = RunResult(
            stdout="ok" if not failed else "",
            stderr="failed" if failed else "",
            exit_code=1 if failed else 0,
            wall_time_s=sum(samples) / len(samples),
            all_times=list(samples),
            completed_runs=len(samples),
            failure_phase="preparation" if failed else None,
        )
        self._last_run_valid = not failed
        self._run_target_called = True
        return json.dumps({
            "exit_code": self._last_run_result.exit_code,
            "wall_time_s": self._last_run_result.wall_time_s,
            "verification_passed": self._last_run_valid,
        })


class AgentBenchmarkProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_diagnosis_can_verify_and_integrate_a_candidate_in_one_hypothesis(self) -> None:
        edit = CompletionResult(content=None, tool_calls=[{
            "id": "edit", "name": "edit_file",
            "arguments": {"path": "work.py", "search": "old", "replace": "new"},
        }])
        verify = CompletionResult(content=None, tool_calls=[{
            "id": "verify", "name": "run_target", "arguments": {},
        }])
        needs_candidate = CompletionResult(content=(
            "RESULT:\nstatus: needs_candidate\ndescription: Implement the index and compare it"
        ))
        false_blocker = CompletionResult(content=(
            "RESULT:\nstatus: blocked\ndescription: The candidate is applied but "
            "run_target() is not exposed in the available tool interface."
        ))
        missing_edit = CompletionResult(content=(
            "RESULT:\nstatus: blocked\ndescription: An A/B cannot test the lookup "
            "without first implementing the candidate."
        ))
        for case, execution in (
            ("ready candidate", [edit, verify]),
            ("candidate still needed", [needs_candidate, edit, verify]),
            ("unimplemented candidate reported as blocked", [missing_edit, edit, verify]),
            ("existing edit preserved after false blocker", [edit, false_blocker, verify]),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "work.py"
                source.write_text("old", encoding="utf-8")
                command = CommandSpec(argv=(sys.executable, "-c", "print('ok')"))
                agent = Agent(
                    target="work.py", project_dir=root, objective="2x speedup",
                    execution_plan=ExecutionPlan(
                        target="work.py", run=command,
                        measurement_plan=MeasurementPlan(timed_commands=(command,)),
                    ),
                )
                agent._checker.set_baseline("ok")
                agent._state.baseline_time_s = agent._state.best_time_s = 10.0
                agent._baseline_samples = agent._best_samples = [10.0]
                measured_sources = []

                async def measure(repeat=1):
                    content = source.read_text(encoding="utf-8")
                    measured_sources.append(content)
                    return RunResult("ok", "", 0, 10.0 if content == "old" else 4.0)

                agent._runtime.run = measure
                replies = [
                    CompletionResult(content="DIRECTIONS:\n1. Kind: diagnose | compare the index lookup"),
                    *execution,
                    CompletionResult(content="RESULT:\nstatus: verified\ndescription: index lookup"),
                    CompletionResult(content=None, tool_calls=[
                        {"id": "apply", "name": "apply_candidate", "arguments": {"candidate_id": "candidate-0001"}},
                        {"id": "integrate", "name": "run_target", "arguments": {}},
                    ]),
                    CompletionResult(content="LESSONS: verified the index lookup\nOBJECTIVE_MET"),
                ]
                agent._complete_with_progress = AsyncMock(side_effect=replies)
                await agent._run_strategy_cycle()

                self.assertEqual(agent._complete_with_progress.await_count, len(replies))
                requests = agent._complete_with_progress.await_args_list
                self.assertIn("run_target", [t["function"]["name"] for t in requests[1].kwargs["tools"]])
                record, = agent._hypothesis_library.session_records(agent.session_id)
                self.assertEqual(record.direction, "Kind: optimize | compare the index lookup")
                self.assertEqual(record.status, "accepted")
                self.assertEqual(record.work["run_target_calls"], 1)
                self.assertIn("old", measured_sources)
                self.assertIn("new", measured_sources)
                self.assertEqual(agent._state.accepted_changes, 1)
                self.assertEqual(source.read_text(), "new")
                archive = agent._artifacts.session_dir
                provenance, = (archive / "branch-provenance.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(json.loads(provenance)["direction"], record.direction)
                events = [json.loads(line) for line in (archive / "transcript.jsonl").read_text(encoding="utf-8").splitlines()]
                promotion, = [event for event in events if event["type"] == "direction_promoted"]
                self.assertEqual(promotion["hypothesis_id"], record.hypothesis_id)

    async def test_cancelled_branch_keeps_completed_verification_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "work.py"
            source.write_text("old", encoding="utf-8")
            command = CommandSpec(argv=(sys.executable, "-c", "print('ok')"))
            agent = Agent(
                target="work.py", project_dir=root, objective="2x speedup",
                execution_plan=ExecutionPlan(
                    target="work.py", run=command,
                    measurement_plan=MeasurementPlan(timed_commands=(command,)),
                ),
            )
            agent._checker.set_baseline("ok")
            agent._state.baseline_time_s = agent._state.best_time_s = 100.0
            agent._baseline_samples = agent._best_samples = [100.0]
            agent._runtime.run = AsyncMock(return_value=RunResult(
                "", "resident exited during initialization", 3, 5.0,
                failure_phase="timed",
                execution_log="===== timed =====\nresident exited during initialization",
            ))
            agent._complete_with_progress = AsyncMock(side_effect=[
                CompletionResult(content="DIRECTIONS:\n1. Kind: diagnose | compare the existing scheduler path"),
                CompletionResult(content=None, tool_calls=[
                    {"id": "edit", "name": "edit_file", "arguments": {
                        "path": "work.py", "search": "old", "replace": "new",
                    }},
                    {"id": "verify", "name": "run_target", "arguments": {}},
                ]),
                asyncio.CancelledError(),
            ])

            with self.assertRaises(asyncio.CancelledError):
                await agent._run_strategy_cycle()

            record, = agent._hypothesis_library.session_records(agent.session_id)
            failure = record.work["last_failed_target"]
            self.assertEqual(record.status, "inconclusive")
            self.assertEqual(record.direction, "Kind: optimize | compare the existing scheduler path")
            self.assertEqual(failure["phase"], "timed")
            self.assertEqual(failure["exit_code"], 3)
            self.assertIn("resident exited during initialization", failure["stderr_tail"])
            self.assertTrue((root / failure["execution_log"]).is_file())
            self.assertEqual(source.read_text(), "old")

            agent._complete_with_progress = AsyncMock(return_value=CompletionResult(
                content="DIRECTIONS:\n1. Test the scheduler initialization with a reversible change",
            ))
            await agent._strategize()
            request = json.dumps(agent._complete_with_progress.call_args.kwargs["messages"])
            self.assertIn("Latest failed run_target (#1)", request)
            self.assertIn("resident exited during initialization", request)

    async def test_source_diagnosis_reuses_completed_reads_in_next_strategy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "work.py").write_text("frame_index = released_slot\n", encoding="utf-8")
            command = CommandSpec(argv=(sys.executable, "-c", "print('ok')"))
            agent = Agent(
                target="work.py", project_dir=root, objective="2x speedup",
                execution_plan=ExecutionPlan(
                    target="work.py", run=command,
                    measurement_plan=MeasurementPlan(timed_commands=(command,)),
                ),
            )
            agent._complete_with_progress = AsyncMock(side_effect=[
                CompletionResult(content="DIRECTIONS:\n1. Kind: diagnose | inspect who owns released slots"),
                CompletionResult(content=None, tool_calls=[{
                    "id": "inspect-slot", "name": "read_file", "arguments": {"path": "work.py"},
                }]),
                CompletionResult(content="RESULT:\nstatus: diagnosed\ndescription: retain the released index"),
                CompletionResult(content="DIRECTIONS:\n1. Kind: optimize | retain the released index"),
            ])

            direction = await agent._strategize()
            result = await agent._run_branch(direction, 1)
            await agent._strategize()

            self.assertEqual(result.outcome, "diagnosed")
            self.assertEqual(agent._complete_with_progress.await_count, 4)
            request = json.dumps(agent._complete_with_progress.call_args.kwargs["messages"])
            self.assertIn("frame_index = released_slot", request)
            self.assertEqual(request.count("frame_index = released_slot"), 1)
            self.assertNotIn("frame_index = released_slot", agent._trunk.messages[-1].content)

    async def test_checked_diagnosis_repeats_only_probe_then_hands_off_to_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "work.py"
            source.write_text("old", encoding="utf-8")
            probe_source = root / "probe.py"
            probe_source.write_text("MARKER = 'scan v2'\n", encoding="utf-8")
            command = CommandSpec(argv=(sys.executable, "-c", "print('ok')"))
            agent = Agent(
                target="work.py", objective="2x speedup", project_dir=root,
                execution_plan=ExecutionPlan(
                    target="work.py", run=command,
                    measurement_plan=MeasurementPlan(timed_commands=(command,)),
                ),
            )
            agent._checker.set_baseline("ok")
            agent._state.baseline_time_s = agent._state.best_time_s = 100.0
            agent._baseline_samples = agent._best_samples = [100.0]
            agent._consolidate = AsyncMock(return_value=False)
            experiment = {
                "action": "experiment",
                "probe": {
                    "command": {"argv": [sys.executable, "probe.py"], "label": "scan marker"},
                    "assertions": {"stdout_contains": ["scan v2"]},
                },
                "steps": [{"command": {
                    "argv": [sys.executable, "-c", (
                        "from pathlib import Path; p=Path('comparisons'); "
                        "p.write_text((p.read_text() if p.is_file() else '') + 'x')"
                    )],
                    "label": "run comparison",
                }}],
            }
            prompts = []
            call_count = 0

            async def respond(**kwargs):
                nonlocal call_count
                call_count += 1
                prompts.append(json.dumps(kwargs["messages"]))
                content = None
                tools = []
                if call_count in {1, 4, 7}:
                    content = (
                        "DIRECTIONS:\n1. Kind: diagnose | Scope: subsystem | compare scan strategies "
                        + ("New evidence: a newer executable should emit the marker." if call_count > 1 else "")
                    )
                elif call_count in {2, 5, 8}:
                    if call_count == 8:
                        probe_source.write_text("print('scan v2')\n", encoding="utf-8")
                    tools = [{"id": str(call_count), "name": "run_diagnostic", "arguments": experiment}]
                elif call_count in {3, 6, 9}:
                    content = (
                        "RESULT:\nstatus: diagnosed\n"
                        "description: the scan comparison supports batching duplicate scans in work.py"
                    )
                elif call_count == 10:
                    content = "DIRECTIONS:\n1. Kind: optimize | batch the duplicate scans in work.py"
                elif call_count == 11:
                    tools = [
                        {"id": "edit", "name": "edit_file", "arguments": {
                            "path": "work.py", "search": "old", "replace": "new",
                        }},
                        {"id": "verify", "name": "run_target", "arguments": {}},
                    ]
                elif call_count == 12:
                    content = "RESULT:\nstatus: verified\ndescription: batch the duplicate scans"
                else:
                    self.fail(f"Unexpected Worker request {call_count}")
                return CompletionResult(
                    content=content,
                    tool_calls=tools,
                    usage={"prompt_tokens": 100_000, "cached_prompt_tokens": 99_990, "completion_tokens": 5},
                )

            async def measure(repeat=1):
                return RunResult("ok", "", 0, 100.0 if source.read_text() == "old" else 70.0)

            agent._runtime.run = AsyncMock(side_effect=measure)
            agent._complete_with_progress = respond
            await agent._run_strategy_cycle()

            first, retry, diagnosed, candidate = agent._hypothesis_library.session_records(agent.session_id)
            self.assertEqual(first.status, "inconclusive")
            self.assertEqual(retry.status, "inconclusive")
            self.assertEqual(diagnosed.status, "diagnosed")
            self.assertEqual(candidate.status, "accepted")
            self.assertEqual((root / "comparisons").read_text(), "x")
            self.assertIn(first.diagnostics[0]["probe"]["check_id"], prompts[3])
            self.assertIn("batching duplicate scans in work.py", prompts[9])
            self.assertEqual(first.work["worker_requests"], 3)
            self.assertEqual(first.work["uncached_input_tokens"], 30)
            self.assertEqual(first.work["input_tokens"], 300_000)
            self.assertEqual(first.work["total_tokens"], 300_015)
            self.assertEqual(first.work["output_tokens"], 15)
            self.assertEqual(first.work["skipped_steps"], 1)
            self.assertEqual(first.work["measurement_status"], "not_attempted")
            self.assertEqual(candidate.work["run_target_calls"], 1)
            self.assertEqual(candidate.work["valid_candidates"], 1)
            self.assertEqual(source.read_text(), "old")
            report = (agent._artifacts.session_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("## Work by Hypothesis", report)

    async def test_inspect_keeps_every_run_after_a_below_threshold_branch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "work.py"
            source.write_text("old", encoding="utf-8")
            command = CommandSpec(argv=("measure",), label="measure")
            agent = Agent(
                target="work.py", objective="2x speedup", project_dir=root,
                execution_plan=ExecutionPlan(
                    target="work.py", run=command,
                    measurement_plan=MeasurementPlan(timed_commands=(command,)),
                    validation_plan=ValidationPlan(steps=(ValidationStep(
                        command=command, purpose="check output",
                    ),)),
                ),
            )
            agent._checker.set_baseline("ok")
            agent._state.best_time_s = 333.56
            agent._state.accepted_changes = 3
            agent._best_samples = [333.56]
            agent._runtime.run = AsyncMock(side_effect=[
                RunResult("wrong", "", 0, 300.0),
                RunResult("ok", "", 0, 332.132916),
            ])
            agent._runtime.run_tests = AsyncMock(return_value=[
                (command, RunResult("", "", 0, 0.1)),
            ])
            direction = "test the staged predicate"
            hypothesis_id = f"{agent.session_id}-h0001"
            inspect = ToolCall("inspect", "inspect_hypothesis", {"hypothesis_id": hypothesis_id})
            agent._objective_met = lambda: False
            agent._strategize = AsyncMock(side_effect=[direction, None])
            observer_completion = AsyncMock(side_effect=AssertionError("unexpected Observer call"))
            agent._observer._llm.complete = observer_completion

            async def exercise_branch(*_args):
                self.assertEqual(agent._source_manager.apply_edit("work.py", "old", "new"), "OK")
                for i in range(2):
                    await agent._executor.execute(ToolCall(str(i), "run_target", {}))
                details = json.loads(await agent._executor.execute(inspect))
                self.assertEqual(len(details["measurements"]), 2)
                return "RESULT:\nstatus: falsified\ndescription: gain below 1%"

            agent._tool_loop = exercise_branch
            await agent._run_strategy_cycle()
            details = json.loads(await agent._executor.execute(inspect))
            failed, passed = details["measurements"]
            self.assertFalse(failed["valid"])
            self.assertFalse(failed["stdout_matches_baseline"])
            self.assertTrue(passed["valid"])
            self.assertTrue(passed["tests_passed"])
            self.assertEqual(passed["samples"], [332.132916])
            self.assertEqual(passed["reference_version"], 3)
            self.assertEqual(passed["reference_samples"], [333.56])
            self.assertEqual(details["status"], "falsified")
            self.assertEqual(details["description"], "gain below 1%")
            self.assertIn("gain below 1%", details["summary"])
            self.assertIn("gain below 1%", agent._hypothesis_history[-1])
            observer_completion.assert_not_awaited()
            self.assertEqual(agent._runtime.run.await_count, 2)
            self.assertEqual(source.read_text(encoding="utf-8"), "old")

    def test_long_measurement_defaults_to_one_sample(self) -> None:
        agent = object.__new__(Agent)
        agent._config = SimpleNamespace(benchmark_runs=0)
        self.assertEqual(agent._benchmark_repeat_count(600.0), 1)

        agent._config = SimpleNamespace(benchmark_runs=3)
        self.assertEqual(agent._benchmark_repeat_count(600.0), 3)

    async def test_observe_reuses_confirmed_preflight_without_rerunning_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("print('ok')\n", encoding="utf-8")
            timed = CommandSpec(argv=("benchmark",), label="benchmark")
            validation = CommandSpec(argv=("validate",), label="validate")
            plan = ExecutionPlan(
                target="main.py",
                run=timed,
                measurement_plan=MeasurementPlan(timed_commands=(timed,)),
                validation_plan=ValidationPlan(steps=(ValidationStep(
                    command=validation,
                    purpose="validate output",
                ),)),
                source_files=("main.py",),
                build_inputs=("main.py",),
            )
            baseline = RunResult(
                stdout="stable output",
                stderr="",
                exit_code=0,
                wall_time_s=50.0,
            )
            agent = Agent(
                target="main.py",
                objective="10x speedup",
                project_dir=root,
                execution_plan=plan,
                initial_baseline=baseline,
                initial_validation_count=1,
            )
            agent._runtime.run = AsyncMock()
            agent._runtime.run_tests = AsyncMock()
            agent._write_preflight = AsyncMock()
            agent._update_state = AsyncMock()
            agent._log = AsyncMock()
            agent._events.emit = AsyncMock()
            agent._persist_benchmark_observation = Mock()
            agent._executor.set_measurement_repeat = Mock()

            observed = await agent._observe()

            self.assertTrue(observed)
            agent._runtime.run.assert_not_awaited()
            agent._runtime.run_tests.assert_not_awaited()
            agent._executor.set_measurement_repeat.assert_called_once_with(1)
            self.assertEqual(agent._state.baseline_time_s, 50.0)

    async def test_observe_uses_reproduced_failure_as_repair_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("print('completed work')\n", encoding="utf-8")
            timed = CommandSpec(argv=("reproducer",), label="reproducer")
            plan = ExecutionPlan(
                target="main.py",
                run=timed,
                measurement_plan=MeasurementPlan(timed_commands=(timed,)),
                validation_plan=ValidationPlan(),
                source_files=("main.py",),
                build_inputs=("main.py",),
                metadata={"session_goal": "repair"},
            )
            contract = SessionContract(
                plan=plan,
                mode=OptimizationMode.RUNTIME,
                goal=SessionGoal.REPAIR,
                objective="make the reproducer exit successfully",
            )
            baseline = RunResult(
                stdout="completed work",
                stderr="shutdown failed",
                exit_code=9,
                wall_time_s=50.0,
            )
            agent = Agent(
                target="main.py",
                project_dir=root,
                session_contract=contract,
                initial_baseline=baseline,
            )
            agent._runtime.run = AsyncMock()
            agent._write_preflight = AsyncMock()
            agent._update_state = AsyncMock()
            agent._log = AsyncMock()
            agent._events.emit = AsyncMock()
            agent._persist_benchmark_observation = Mock()
            agent._executor.set_measurement_repeat = Mock()

            observed = await agent._observe()

            self.assertTrue(observed)
            agent._runtime.run.assert_not_awaited()
            agent._executor.set_measurement_repeat.assert_called_once_with(1)
            self.assertTrue(agent._checker.has_baseline)
            self.assertFalse(agent._objective_met())

    async def test_long_measurement_reuses_verified_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("new\n", encoding="utf-8")
            manager = SourceManager(root)
            executor = _StateTimingExecutor(source, [600.0], [480.0])
            agent = self._agent(root, executor, manager)
            agent._state.best_time_s = 600.0
            agent._best_samples = [600.0]
            await executor._run_target()

            measurement = await agent._measure_candidate_against_reference("test")

            self.assertIsNotNone(measurement)
            assert measurement is not None
            self.assertTrue(measurement.comparison.accepted)
            self.assertEqual(measurement.comparison.candidate_median_s, 480.0)
            self.assertEqual(executor.states, ["new"])
            self.assertEqual(len(agent._benchmark_observations), 1)

    def _agent(
        self,
        root: Path,
        executor: _StateTimingExecutor,
        manager: SourceManager,
    ) -> Agent:
        agent = object.__new__(Agent)
        agent._state = OptimizationState(best_time_s=1.0, baseline_time_s=1.0)
        agent._config = SimpleNamespace(benchmark_runs=5)
        agent._benchmark_gate = BenchmarkGate(0.01)
        agent._best_samples = [1.0] * 5
        agent._source_manager = manager
        agent._executor = executor
        agent._benchmark_observations = []
        agent._artifacts = SessionArtifacts(root, {})
        agent._benchmark_observations_path = agent._artifacts.ensure_stream(
            "benchmark-observations.jsonl"
        )
        agent._log = _async_noop
        agent._log_tool_call = _async_noop
        agent._hypothesis_sequence = 1
        agent._measurement_context = "hypothesis 1"
        executor._record_measurement = agent._record_target_measurement
        return agent

    async def test_fresh_reference_rejects_stale_baseline_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("candidate")
            self.assertEqual(manager.apply_edit("main.py", "old", "new"), "OK")
            executor = _StateTimingExecutor(
                source,
                reference_samples=[0.70] * 5,
                candidate_samples=[0.80] * 5,
            )
            agent = self._agent(root, executor, manager)

            measurement = await agent._measure_candidate_against_reference("test")

            self.assertIsNotNone(measurement)
            assert measurement is not None
            self.assertFalse(measurement.comparison.accepted)
            self.assertEqual(measurement.comparison.baseline_median_s, 0.70)
            self.assertEqual(executor.states, ["old", "new"])
            self.assertEqual(source.read_text(encoding="utf-8"), "new\n")
            observations = agent._benchmark_observations_path.read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(observations), 2)
            self.assertEqual(json.loads(observations[0])["samples"], [0.70] * 5)
            self.assertIn("cpu_affinity", json.loads(observations[0])["environment"])
            manager.end_branch()

    async def test_reference_failure_restores_candidate_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("candidate")
            manager.apply_edit("main.py", "old", "new")
            executor = _StateTimingExecutor(
                source, [1.0] * 5, [0.8] * 5, fail_variant="reference"
            )
            agent = self._agent(root, executor, manager)

            self.assertIsNone(await agent._measure_candidate_against_reference("test"))
            self.assertEqual(executor.states, ["old"])
            self.assertEqual(source.read_text(encoding="utf-8"), "new\n")
            failure = agent._mechanical_failure_description()
            self.assertIn("reference benchmark failed mechanical verification", failure)
            self.assertIn("phase=preparation", failure)
            self.assertIn("exit=1", failure)
            self.assertIn("stderr_tail=failed", failure)
            manager.end_branch()

    async def test_candidate_failure_leaves_outer_transaction_recoverable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("candidate")
            manager.apply_edit("main.py", "old", "new")
            executor = _StateTimingExecutor(
                source, [1.0] * 5, [0.8] * 5, fail_variant="candidate"
            )
            agent = self._agent(root, executor, manager)

            self.assertIsNone(await agent._measure_candidate_against_reference("test"))
            self.assertEqual(executor.states, ["old", "new"])
            self.assertEqual(source.read_text(encoding="utf-8"), "new\n")
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")

    async def test_branch_closed_after_a_valid_probe_skips_acceptance_measurement(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("diagnostic_change")
            executor = _StateTimingExecutor(
                source,
                reference_samples=[1.0] * 5,
                candidate_samples=[0.8] * 5,
            )
            agent = self._agent(root, executor, manager)
            agent._trunk = Conversation()
            agent._update_state = _async_noop
            agent._measurement_repeat = 5
            agent._measure_candidate_against_reference = AsyncMock()

            async def diagnostic_tool_loop(*_args, **_kwargs):
                self.assertEqual(
                    manager.apply_edit("main.py", "old", "new"), "OK"
                )
                await executor._run_target(repeat=5)
                return (
                    "RESULT:\nstatus: diagnosed\n"
                    "description: controlled change localizes the cost"
                )

            agent._tool_loop = diagnostic_tool_loop
            result = await agent._run_active_branch("Kind: diagnose | isolate cost", 1)
            self.assertEqual(result.outcome, "diagnosed")
            self.assertFalse(result.success)
            self.assertIsNone(result.time_s)
            self.assertIsNone(result.artifact)
            agent._measure_candidate_against_reference.assert_not_awaited()
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")

    async def test_branch_records_fresh_reference_failure_instead_of_losing_it(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("candidate")
            executor = _StateTimingExecutor(
                source,
                reference_samples=[1.0] * 5,
                candidate_samples=[0.8] * 5,
                fail_variant="reference",
            )
            agent = self._agent(root, executor, manager)
            agent._trunk = Conversation()
            agent._update_state = _async_noop
            agent._measurement_repeat = 5

            async def candidate_tool_loop(*_args, **_kwargs):
                self.assertEqual(
                    manager.apply_edit("main.py", "old", "new"),
                    "OK",
                )
                await executor._run_target(repeat=5)
                return (
                    "RESULT:\nstatus: verified\ntime_s: 0.8\n"
                    "description: candidate passed its direct verification"
                )

            agent._tool_loop = candidate_tool_loop

            result = await agent._run_active_branch("optimize main", 1)

            self.assertFalse(result.success)
            self.assertEqual(result.outcome, "inconclusive")
            self.assertIn(
                "reference benchmark failed mechanical verification",
                result.description,
            )
            self.assertIn("phase=preparation", result.description)
            self.assertNotIn(
                "branch ended with unverified source changes",
                result.description,
            )
            self.assertEqual(source.read_text(encoding="utf-8"), "new\n")
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")


async def _async_noop(*_args, **_kwargs) -> None:
    return None


if __name__ == "__main__":
    unittest.main()
