from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from eleos.core.agent import Agent
from eleos.core.benchmark import BenchmarkGate
from eleos.core.conversation import Conversation
from eleos.core.source_manager import SourceManager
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


class _StateTimingExecutor:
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

    def _invalidate_verification(self) -> None:
        self._run_target_called = False
        self._last_run_valid = None
        self._last_run_result = None

    async def _run_target(self, repeat: int = 1) -> str:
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
            executor._last_run_result = RunResult(
                stdout="ok",
                stderr="",
                exit_code=0,
                wall_time_s=480.0,
            )
            executor._last_run_valid = True
            agent = self._agent(root, executor, manager)
            agent._state.best_time_s = 600.0
            agent._best_samples = [600.0]

            measurement = await agent._measure_candidate_against_reference("test")

            self.assertIsNotNone(measurement)
            assert measurement is not None
            self.assertTrue(measurement.comparison.accepted)
            self.assertEqual(measurement.comparison.candidate_median_s, 480.0)
            self.assertEqual(executor.states, [])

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
        agent._benchmark_observations_path = root / ".eleos" / "benchmark.jsonl"
        agent._benchmark_observations_path.parent.mkdir(parents=True)
        agent._benchmark_observations_path.write_text("", encoding="utf-8")
        agent._log = _async_noop
        agent._log_tool_call = _async_noop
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
