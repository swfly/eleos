from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from eleos.core.agent import Agent, BranchResult, CandidateMeasurement
from eleos.core.benchmark import BenchmarkComparison
from eleos.core.candidates import CandidateArtifact, CandidateStore
from eleos.core.conversation import Conversation, ToolCall
from eleos.core.objective import parse_objective
from eleos.core.source_manager import SourceManager
from eleos.core.tools import ToolExecutor, get_tools_for_state
from eleos.messages import OptimizationState
from eleos.projects import SessionGoal
from eleos.shell.runner import RunResult
from eleos.verifier.checker import Checker


def make_candidate(
    edits: tuple[dict[str, str], ...], candidate_id: str = "candidate-0001"
) -> CandidateArtifact:
    return CandidateArtifact(
        candidate_id=candidate_id,
        sequence=1,
        direction="replace slow implementation",
        description="verified branch",
        time_s=0.5,
        speedup=2.0,
        edits=edits,
        unified_diff="--- a/main.py\n+++ b/main.py\n",
        reference_samples=(1.0, 1.01, 0.99),
        candidate_samples=(0.5, 0.51, 0.49),
        benchmark_observations=({
            "variant": "reference",
            "environment": {"cpu_affinity": "0-3"},
        },),
    )


class SourceCandidateTests(unittest.TestCase):
    def test_contract_modification_roots_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "docs").mkdir()
            (root / "src" / "main.py").write_text("old\n", encoding="utf-8")
            (root / "docs" / "guide.md").write_text("old\n", encoding="utf-8")
            manager = SourceManager(root, modifiable_roots=("src",))
            manager.begin_branch("bounded")

            self.assertEqual(
                manager.apply_edit("src/main.py", "old", "new"), "OK"
            )
            with self.assertRaisesRegex(ValueError, "modification boundary"):
                manager.apply_edit("docs/guide.md", "old", "new")
            manager.end_branch()

    def test_original_snapshot_is_created_from_successful_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("dynamic tracking")

            self.assertIn("No match", manager.apply_edit(
                "main.py", "missing", "ignored"
            ))
            self.assertIsNone(manager.get_snapshot("original"))
            self.assertEqual(manager.apply_edit("main.py", "old", "new"), "OK")
            self.assertEqual(manager.create_file("helper.py", "created\n"), "OK")
            manager.commit_branch()

            snapshot = manager.get_snapshot("original")
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertEqual(snapshot.files["main.py"], "old\n")
            self.assertIsNone(snapshot.files["helper.py"])
            self.assertEqual(
                manager.get_tracked_files(), {"main.py", "helper.py"}
            )

    def test_reverted_branch_has_no_net_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("reverted")

            self.assertEqual(manager.apply_edit("main.py", "old", "new"), "OK")
            self.assertTrue(manager.has_branch_changes())
            self.assertEqual(manager.apply_edit("main.py", "new", "old"), "OK")
            self.assertFalse(manager.has_branch_changes())
            manager.end_branch()

    def test_exact_multi_edit_and_created_file_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("value = 1\nprint(value)\n", encoding="utf-8")
            manager = SourceManager(root)

            manager.begin_branch("measured")
            self.assertEqual(manager.apply_edit("main.py", "value = 1", "value = 2"), "OK")
            self.assertEqual(manager.apply_edit("main.py", "print(value)", "print(value * 2)"), "OK")
            self.assertEqual(manager.create_file("helper.py", "FACTOR = 2\n"), "OK")
            expected = source.read_text(encoding="utf-8")
            edits = manager.get_branch_edits()
            diff = manager.get_branch_diff()
            self.assertIn("+value = 2", diff)
            self.assertIn("+++ b/helper.py", diff)
            manager.end_branch()

            manager.begin_branch("consolidation")
            self.assertEqual(manager.apply_edits(edits), [])
            self.assertEqual(source.read_text(encoding="utf-8"), expected)
            self.assertEqual((root / "helper.py").read_text(encoding="utf-8"), "FACTOR = 2\n")
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "value = 1\nprint(value)\n")
            self.assertFalse((root / "helper.py").exists())

    def test_conflicting_candidate_has_no_partial_effect(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("alpha\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("consolidation")

            errors = manager.apply_edits([
                {"path": "main.py", "search": "alpha", "replace": "beta"},
                {"path": "main.py", "search": "missing", "replace": "gamma"},
            ])

            self.assertTrue(errors)
            self.assertEqual(source.read_text(encoding="utf-8"), "alpha\n")
            self.assertEqual(manager.get_branch_edits(), [])
            manager.end_branch()

    def test_suspend_and_resume_preserve_exact_candidate_and_edit_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("candidate")
            self.assertEqual(manager.apply_edit("main.py", "old", "new"), "OK")
            self.assertEqual(manager.create_file("helper.py", "created\n"), "OK")
            edits = manager.get_branch_edits()

            checkpoint = manager.suspend_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")
            self.assertFalse((root / "helper.py").exists())
            self.assertIn("suspended", manager.apply_edit("main.py", "old", "bad"))
            self.assertIn("suspended", manager.create_file("other.py", "bad"))

            manager.resume_branch(checkpoint)
            self.assertEqual(source.read_text(encoding="utf-8"), "new\n")
            self.assertEqual(
                (root / "helper.py").read_text(encoding="utf-8"), "created\n"
            )
            self.assertEqual(manager.get_branch_edits(), edits)
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")
            self.assertFalse((root / "helper.py").exists())


class CandidateStoreTests(unittest.TestCase):
    def test_persists_complete_candidate_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = make_candidate((
                {"path": "main.py", "search": "old", "replace": "new"},
                {"path": "new.py", "create": "content\n"},
            ))
            path = CandidateStore(root).save(candidate)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["candidate_id"], candidate.candidate_id)
            self.assertEqual(payload["direction"], candidate.direction)
            self.assertEqual(payload["time_s"], 0.5)
            self.assertEqual(payload["speedup"], 2.0)
            self.assertEqual(payload["edits"][1]["create"], "content\n")
            self.assertEqual(payload["unified_diff"], candidate.unified_diff)
            self.assertEqual(payload["schema_version"], 3)
            self.assertEqual(payload["reference_samples"], [1.0, 1.01, 0.99])
            self.assertEqual(payload["candidate_samples"], [0.5, 0.51, 0.49])
            self.assertEqual(
                payload["benchmark_observations"][0]["environment"]["cpu_affinity"],
                "0-3",
            )

    def test_rejects_unsafe_candidate_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            candidate = make_candidate((), "../outside")
            with self.assertRaises(ValueError):
                CandidateStore(Path(directory)).save(candidate)


class CandidateToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_cache_hits_and_invalidates_after_edit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("value = 1\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("cache invalidation")
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())
            read = ToolCall(
                id="read",
                name="read_file",
                arguments={"path": "main.py"},
            )

            first = await executor.execute(read)
            second = await executor.execute(read)
            self.assertEqual(first, second)
            self.assertEqual(executor.discovery_cache_stats["hits"], 1)
            self.assertEqual(executor.discovery_cache_stats["misses"], 1)

            edited = await executor.execute(ToolCall(
                id="edit",
                name="edit_file",
                arguments={
                    "path": "main.py",
                    "search": "value = 1",
                    "replace": "value = 2",
                },
            ))
            self.assertEqual(edited, "OK")
            third = await executor.execute(read)
            self.assertIn("value = 2", third)
            self.assertEqual(executor.discovery_cache_stats["misses"], 2)
            manager.end_branch()

            restored = await executor.execute(read)
            self.assertIn("value = 1", restored)
            self.assertEqual(executor.discovery_cache_stats["misses"], 3)

    async def test_discovery_tools_map_cuda_and_generated_build_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src" / "nested").mkdir(parents=True)
            (root / "src" / "nested" / "kernel.cu").write_text(
                "__global__ void kernel() {}\n", encoding="utf-8"
            )
            build = root / ".eleos" / "build" / "cmake-release"
            build.mkdir(parents=True)
            (build / "compile_commands.json").write_text(
                '[{"command":"nvcc -arch=sm_86 src/nested/kernel.cu"}]\n',
                encoding="utf-8",
            )
            (root / ".eleos" / "session.json").write_text(
                '{"private":"session"}\n', encoding="utf-8"
            )
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())

            files = await executor.execute(ToolCall(
                id="files",
                name="list_files",
                arguments={"path": "src", "pattern": "*.cu", "recursive": True},
            ))
            cuda = await executor.execute(ToolCall(
                id="cuda",
                name="search",
                arguments={
                    "pattern": "__global__",
                    "path": "src",
                    "file_pattern": "*.cu",
                },
            ))
            build_files = await executor.execute(ToolCall(
                id="build-files",
                name="list_files",
                arguments={"path": ".eleos", "recursive": True},
            ))
            command = await executor.execute(ToolCall(
                id="command",
                name="search",
                arguments={
                    "pattern": "sm_86",
                    "path": ".eleos/build",
                    "file_pattern": "*.json",
                },
            ))

            self.assertIn("src/nested/kernel.cu", files)
            self.assertIn("src/nested/kernel.cu:1", cuda)
            self.assertIn(".eleos/build/cmake-release/compile_commands.json", build_files)
            self.assertNotIn("session.json", build_files)
            self.assertIn("compile_commands.json:1", command)

    async def test_invalid_regex_explains_literal_search_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.cpp").write_text("target(foo)\n", encoding="utf-8")
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())

            result = await executor.execute(ToolCall(
                id="regex",
                name="search",
                arguments={
                    "pattern": "target(",
                    "file_pattern": "*.cpp",
                    "regex": True,
                },
            ))

            self.assertTrue(result.startswith("Error: [invalid_regex]"))
            self.assertIn("regex=false", result)

    async def test_search_requires_a_selective_file_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())

            missing = await executor.execute(ToolCall(
                id="missing-filter",
                name="search",
                arguments={"pattern": "target"},
            ))
            broad = await executor.execute(ToolCall(
                id="broad-filter",
                name="search",
                arguments={"pattern": "target", "file_pattern": "*"},
            ))

            self.assertIn("[missing_argument]", missing)
            self.assertIn("'file_pattern'", missing)
            self.assertIn("[unfiltered_search]", broad)
            (root / "single.txt").write_text("target", encoding="utf-8")
            result = await executor.execute(ToolCall("single", "search", {"pattern": "target", "path": "single.txt"}))
            self.assertIn("single.txt:1:", result)

    async def test_large_read_directs_model_to_targeted_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "compile_commands.json").write_text(
                "x" * 50_000, encoding="utf-8"
            )
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())

            result = await executor.execute(ToolCall(
                id="large",
                name="read_file",
                arguments={"path": "compile_commands.json"},
            ))

            self.assertLess(len(result), 41_000)
            self.assertIn("use search", result)

    async def test_read_file_uses_zero_based_offset_and_line_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.cpp").write_text(
                "one\ntwo\nthree\nfour\nfive\n", encoding="utf-8"
            )
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())

            result = await executor.execute(ToolCall(
                id="window",
                name="read_file",
                arguments={"path": "main.cpp", "offset": 2, "limit": 2},
            ))

            self.assertEqual(result, "3: three\n4: four")

    async def test_malformed_edit_calls_are_rejected_before_source_manager(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("value = 1\n", encoding="utf-8")
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())

            missing = await executor.execute(ToolCall(
                id="missing", name="edit_file",
                arguments={"path": "main.py", "replace": "value = 2"},
            ))
            self.assertTrue(missing.startswith("Error: [missing_argument]"))
            self.assertIn("'search'", missing)
            self.assertIn("retryable=yes", missing)

            no_op = await executor.execute(ToolCall(
                id="no-op", name="edit_file",
                arguments={
                    "path": "main.py",
                    "search": "value = 1",
                    "replace": "value = 1",
                },
            ))
            self.assertTrue(no_op.startswith("Error: [no_op_edit]"))
            self.assertIn("read_file", no_op)
            self.assertEqual((root / "main.py").read_text(encoding="utf-8"), "value = 1\n")

    async def test_directory_read_explains_the_correct_tool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())
            result = await executor.execute(ToolCall(
                id="directory", name="read_file", arguments={"path": "."}
            ))
            self.assertTrue(result.startswith("Error: [path_is_directory]"))
            self.assertIn("list_files", result)

    async def test_tools_are_consolidation_only_and_invalidate_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("consolidation")
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())
            candidate = make_candidate((
                {"path": "main.py", "search": "old", "replace": "new"},
            ))
            executor.register_candidates([candidate])
            executor._run_target_called = True
            executor._last_run_valid = True
            executor._last_run_result = SimpleNamespace()

            branch_names = {tool["function"]["name"] for tool in get_tools_for_state("branch")}
            consolidate_names = {
                tool["function"]["name"] for tool in get_tools_for_state("consolidate")
            }
            self.assertNotIn("apply_candidate", branch_names)
            self.assertIn("apply_candidate", consolidate_names)

            inspected = await executor.execute(ToolCall(
                id="inspect", name="inspect_candidate",
                arguments={"candidate_id": candidate.candidate_id},
            ))
            self.assertEqual(json.loads(inspected)["edits"][0]["replace"], "new")
            applied = await executor.execute(ToolCall(
                id="apply", name="apply_candidate",
                arguments={"candidate_id": candidate.candidate_id},
            ))
            self.assertTrue(applied.startswith("OK:"))
            self.assertEqual((root / "main.py").read_text(encoding="utf-8"), "new\n")
            self.assertFalse(executor._run_target_called)
            self.assertIsNone(executor._last_run_valid)
            self.assertIsNone(executor._last_run_result)
            manager.end_branch()

    async def test_run_target_rejects_active_branch_with_no_net_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("reverted")
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())

            self.assertEqual(manager.apply_edit("main.py", "old", "temporary"), "OK")
            self.assertEqual(manager.apply_edit("main.py", "temporary", "old"), "OK")
            self.assertFalse(manager.has_branch_changes())

            result = await executor.execute(ToolCall(
                id="run", name="run_target", arguments={}
            ))

            self.assertTrue(result.startswith("Error: [no_net_changes]"))
            self.assertFalse(executor._run_target_called)
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")

    async def test_unknown_candidate_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executor = ToolExecutor(
                SourceManager(Path(directory)), SimpleNamespace(), Checker()
            )
            result = await executor.execute(ToolCall(
                id="unknown", name="apply_candidate",
                arguments={"candidate_id": "unknown"},
            ))
            self.assertIn("Unknown candidate ID", result)

    async def test_conflicting_candidate_preserves_previous_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("base\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("consolidation")
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())
            first = make_candidate((
                {"path": "main.py", "search": "base", "replace": "first"},
            ), "candidate-0001")
            conflicting = make_candidate((
                {"path": "main.py", "search": "base", "replace": "second"},
            ), "candidate-0002")
            executor.register_candidates([first, conflicting])

            first_result = await executor.execute(ToolCall(
                id="first", name="apply_candidate",
                arguments={"candidate_id": first.candidate_id},
            ))
            conflict_result = await executor.execute(ToolCall(
                id="conflict", name="apply_candidate",
                arguments={"candidate_id": conflicting.candidate_id},
            ))

            self.assertTrue(first_result.startswith("OK:"))
            self.assertTrue(conflict_result.startswith("Error:"))
            self.assertEqual(source.read_text(encoding="utf-8"), "first\n")
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "base\n")


class ConsolidationRollbackTests(unittest.TestCase):
    def test_repair_consolidation_commits_verified_fix_without_benchmark_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("broken\n", encoding="utf-8")
            manager = SourceManager(root)
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())
            artifact = make_candidate((
                {"path": "main.py", "search": "broken", "replace": "fixed"},
            ))
            agent = object.__new__(Agent)
            agent._session_goal = SessionGoal.REPAIR
            agent._repair_completed = False
            agent._state = OptimizationState(baseline_time_s=1.0, best_time_s=1.0)
            agent._source_manager = manager
            agent._executor = executor
            agent._config = SimpleNamespace(model="test", temperature=0.0)
            agent._trunk = Conversation()
            agent._objective = "make shutdown exit successfully"
            agent._integration_lessons = []
            agent._update_state = _async_noop
            agent._log = _async_noop

            async def successful_tool_loop(*_args):
                result = await executor.execute(ToolCall(
                    id="apply", name="apply_candidate",
                    arguments={"candidate_id": artifact.candidate_id},
                ))
                self.assertTrue(result.startswith("OK:"))
                executor._run_target_called = True
                executor._last_run_valid = True
                executor._last_run_result = RunResult(
                    "same output", "", 0, 2.0
                )
                return "LESSONS: repaired ownership order\nOBJECTIVE_MET"

            agent._tool_loop = successful_tool_loop
            branch = BranchResult(
                direction=artifact.direction,
                success=True,
                time_s=2.0,
                speedup=1.0,
                description="verified repair",
                edits=list(artifact.edits),
                candidate_id=artifact.candidate_id,
                unified_diff=artifact.unified_diff,
                artifact=artifact,
            )

            should_continue = asyncio.run(agent._consolidate(branch))

            self.assertFalse(should_continue)
            self.assertTrue(agent._repair_completed)
            self.assertEqual(source.read_text(encoding="utf-8"), "fixed\n")
            self.assertEqual(agent._state.best_time_s, 2.0)

    def test_successful_consolidation_commits_candidate_and_updates_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())
            artifact = make_candidate((
                {"path": "main.py", "search": "old", "replace": "new"},
            ))

            agent = object.__new__(Agent)
            agent._state = OptimizationState(baseline_time_s=1.0, best_time_s=1.0)
            agent._source_manager = manager
            agent._executor = executor
            agent._config = SimpleNamespace(model="test", temperature=0.0)
            agent._trunk = Conversation()
            retained = ToolCall(
                id="retained-read",
                name="read_file",
                arguments={"path": "main.py"},
            )
            agent._trunk.add_assistant("inspect original", [retained])
            agent._trunk.add_tool_result(
                retained.id, retained.name, "original source says old"
            )
            agent._trunk.compact_with_tool_evidence(
                "selected candidate",
                tool_names=frozenset({"read_file"}),
            )
            agent._objective = "3x speedup"
            agent._performance_objective = parse_objective(agent._objective)
            agent._integration_lessons = []
            agent._best_samples = [1.0, 1.0, 1.0]
            agent._update_state = _async_noop
            agent._log = _async_noop
            agent._gap_description = lambda: "2.00x of 3.00x"

            async def successful_tool_loop(*_args):
                result = await executor.execute(ToolCall(
                    id="apply", name="apply_candidate",
                    arguments={"candidate_id": artifact.candidate_id},
                ))
                self.assertTrue(result.startswith("OK:"))
                executor._run_target_called = True
                executor._last_run_valid = True
                return (
                    "FINAL_TIME: 0.5\n"
                    "LESSONS: Exact candidate replay preserved behavior and improved time."
                )

            accepted = BenchmarkComparison(
                accepted=True,
                baseline_median_s=1.0,
                candidate_median_s=0.5,
                speedup=2.0,
                relative_improvement=0.5,
                confidence_margin_s=0.0,
                reason="improvement exceeds noise",
            )
            measurement = CandidateMeasurement(
                comparison=accepted,
                reference_result=RunResult("ok", "", 0, 1.0, all_times=[1.0] * 3),
                candidate_result=RunResult("ok", "", 0, 0.5, all_times=[0.5] * 3),
                observations=(),
            )

            agent._tool_loop = successful_tool_loop
            agent._measure_candidate_against_reference = AsyncMock(
                return_value=measurement
            )
            branch = BranchResult(
                direction=artifact.direction,
                success=True,
                time_s=artifact.time_s,
                speedup=artifact.speedup,
                description=artifact.description,
                edits=list(artifact.edits),
                candidate_id=artifact.candidate_id,
                unified_diff=artifact.unified_diff,
                artifact=artifact,
            )

            should_continue = asyncio.run(agent._consolidate(branch))

            self.assertTrue(should_continue)
            self.assertEqual(source.read_text(encoding="utf-8"), "new\n")
            self.assertEqual(agent._state.best_time_s, 0.5)
            self.assertEqual(agent._state.speedup, 2.0)
            self.assertEqual(len(agent._state.history), 1)
            self.assertIn("Exact candidate replay", agent._integration_lessons[0])
            self.assertEqual(agent._trunk.retained_tool_evidence(), [])
            manager.begin_branch("proves-no-active-rollback")
            manager.end_branch()

    def test_failed_verification_rolls_back_applied_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())
            artifact = make_candidate((
                {"path": "main.py", "search": "old", "replace": "new"},
            ))

            agent = object.__new__(Agent)
            agent._state = OptimizationState(baseline_time_s=1.0, best_time_s=1.0)
            agent._source_manager = manager
            agent._executor = executor
            agent._config = SimpleNamespace(model="test", temperature=0.0)
            agent._trunk = Conversation()
            retained = ToolCall(
                id="retained-read",
                name="read_file",
                arguments={"path": "main.py"},
            )
            agent._trunk.add_assistant("inspect original", [retained])
            agent._trunk.add_tool_result(
                retained.id, retained.name, "original source says old"
            )
            agent._trunk.compact_with_tool_evidence(
                "selected candidate",
                tool_names=frozenset({"read_file"}),
            )
            agent._objective = "2x speedup"
            agent._integration_lessons = []
            agent._update_state = _async_noop
            agent._log = _async_noop
            agent._gap_description = lambda: "1.00x of 2.00x"

            async def failed_tool_loop(*_args):
                result = await executor.execute(ToolCall(
                    id="apply", name="apply_candidate",
                    arguments={"candidate_id": artifact.candidate_id},
                ))
                self.assertTrue(result.startswith("OK:"))
                executor._run_target_called = True
                executor._last_run_valid = False
                return (
                    "FINAL_TIME: 0.5\n"
                    "LESSONS: The integrated candidate failed mechanical verification; "
                    "do not treat its timing as optimization evidence."
                )

            agent._tool_loop = failed_tool_loop
            branch = BranchResult(
                direction=artifact.direction,
                success=True,
                time_s=artifact.time_s,
                speedup=artifact.speedup,
                description=artifact.description,
                edits=list(artifact.edits),
                candidate_id=artifact.candidate_id,
                unified_diff=artifact.unified_diff,
                artifact=artifact,
            )

            should_continue = asyncio.run(agent._consolidate(branch))
            self.assertTrue(should_continue)
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")
            self.assertIn(
                "failed mechanical verification",
                agent._integration_lessons[0],
            )
            retained_context = agent._trunk.messages[-1].content or ""
            self.assertIn("original source says old", retained_context)
            self.assertEqual(len(agent._trunk.retained_tool_evidence()), 1)

    def test_unexpected_branch_exception_rolls_back_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            agent = object.__new__(Agent)
            agent._source_manager = manager
            agent._log = _async_noop

            async def failing_branch(*_args):
                self.assertEqual(
                    manager.apply_edit("main.py", "old", "temporary"), "OK"
                )
                raise RuntimeError("unexpected failure")

            agent._run_active_branch = failing_branch
            with self.assertRaisesRegex(RuntimeError, "unexpected failure"):
                asyncio.run(agent._run_branch("test failure", 1))
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")

    def test_unexpected_measurement_exception_rolls_back_consolidation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("old\n", encoding="utf-8")
            manager = SourceManager(root)
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())
            artifact = make_candidate((
                {"path": "main.py", "search": "old", "replace": "new"},
            ))
            agent = object.__new__(Agent)
            agent._state = OptimizationState(baseline_time_s=1.0, best_time_s=1.0)
            agent._source_manager = manager
            agent._executor = executor
            agent._config = SimpleNamespace(model="test", temperature=0.0)
            agent._trunk = Conversation()
            agent._objective = "2x speedup"
            agent._update_state = _async_noop
            agent._log = _async_noop
            agent._gap_description = lambda: "1.00x of 2.00x"

            async def tool_loop(*_args):
                await executor.execute(ToolCall(
                    id="apply", name="apply_candidate",
                    arguments={"candidate_id": artifact.candidate_id},
                ))
                executor._run_target_called = True
                executor._last_run_valid = True
                return "FINAL_TIME: 0.5"

            async def failed_measurement(*_args):
                raise RuntimeError("measurement failure")

            agent._tool_loop = tool_loop
            agent._measure_candidate_against_reference = failed_measurement
            branch = BranchResult(
                direction=artifact.direction,
                success=True,
                time_s=artifact.time_s,
                speedup=artifact.speedup,
                description=artifact.description,
                edits=list(artifact.edits),
                candidate_id=artifact.candidate_id,
                unified_diff=artifact.unified_diff,
                artifact=artifact,
            )

            with self.assertRaisesRegex(RuntimeError, "measurement failure"):
                asyncio.run(agent._consolidate(branch))
            self.assertEqual(source.read_text(encoding="utf-8"), "old\n")


async def _async_noop(*_args, **_kwargs) -> None:
    return None


if __name__ == "__main__":
    unittest.main()
