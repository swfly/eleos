from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from eleos.core.agent import Agent
from eleos.core.conversation import ToolCall
from eleos.core.source_manager import SourceManager
from eleos.core.tools import ToolExecutor, get_tools_for_state
from eleos.llm.client import CompletionResult
from eleos.projects import (
    CommandSpec,
    ExecutionPlan,
    MeasurementPlan,
    OptimizationMode,
    SessionContract,
)
from eleos.shell.runner import RunResult
from eleos.verifier.checker import Checker


def test_revert_edits_restores_only_eleos_changes_and_preserves_user_files() -> None:
    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            user_file = root / "user_dirty.cpp"
            user_file.write_text("user uncommitted work\n", encoding="utf-8")
            target = root / "hot.cpp"
            target.write_text("int x = 1;\n", encoding="utf-8")

            sm = SourceManager(root)
            sm.begin_branch("flexible-v0")
            executor = ToolExecutor(sm, SimpleNamespace(), Checker())

            assert await executor.execute(ToolCall(
                id="e1", name="edit_file",
                arguments={"path": "hot.cpp", "search": "int x = 1;", "replace": "int x = 99;"},
            )) == "OK"
            assert await executor.execute(ToolCall(
                id="c1", name="create_file",
                arguments={"path": "scratch_helper.h", "content": "// temp\n"},
            )) == "OK"
            assert target.read_text(encoding="utf-8") == "int x = 99;\n"
            assert (root / "scratch_helper.h").exists()

            reverted = json.loads(await executor.execute(ToolCall(
                id="r1", name="revert_edits", arguments={},
            )))
            assert reverted["status"] == "clean"
            assert set(reverted["reverted_files"]) == {"hot.cpp", "scratch_helper.h"}
            assert target.read_text(encoding="utf-8") == "int x = 1;\n"
            assert not (root / "scratch_helper.h").exists()
            # Pre-existing user dirty file must remain untouched.
            assert user_file.read_text(encoding="utf-8") == "user uncommitted work\n"
            # Branch remains active for subsequent transactional edits.
            assert sm.branch_active
            assert not sm.has_branch_changes()

    asyncio.run(scenario())


def test_destructive_shell_commands_are_mechanically_blocked() -> None:
    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker())
            for cmd in (
                "git reset --hard HEAD",
                "git checkout -- src/hot.cpp",
                "git restore src/hot.cpp",
                "git clean -fd",
                "git stash clear",
                "rm -rf .",
                "Remove-Item -Recurse -Force .git",
            ):
                res = await executor.execute(ToolCall(
                    id="s", name="run_shell", arguments={"command": cmd},
                ))
                assert "destructive_shell_blocked" in res, f"Expected block for: {cmd}"

    asyncio.run(scenario())


def test_flexible_loop_refines_regression_commits_win_and_rolls_back_tail_edits(tmp_path: Path) -> None:
    async def scenario() -> None:
        hot = tmp_path / "hot.py"
        hot.write_text("MODE = 'base'\n", encoding="utf-8")
        untouched = tmp_path / "user_dirty.txt"
        untouched.write_text("keep me\n", encoding="utf-8")

        cmd = CommandSpec((sys.executable, "-c", "print('ok')"))
        plan = ExecutionPlan(target="hot.py", run=cmd, measurement_plan=MeasurementPlan((cmd,)))
        contract = SessionContract(plan=plan, mode=OptimizationMode.RUNTIME, objective="2x speedup")

        agent = Agent(
            target="hot.py",
            project_dir=tmp_path,
            session_contract=contract,
            benchmark_runs=1,
            initial_baseline=RunResult("ok", "", 0, 50.0),
            flexible_exploration=True,
        )

        # Tool visibility check: flexible exposes revert_edits & run_shell, no legacy candidate tools.
        flex_tools = {t["function"]["name"] for t in get_tools_for_state("flexible")}
        assert {"edit_file", "create_file", "revert_edits", "run_shell", "run_target"} <= flex_tools
        assert "apply_candidate" not in flex_tools

        async def fake_measure(repeat: int = 1) -> RunResult:
            text = hot.read_text(encoding="utf-8")
            if "'slow'" in text:
                return RunResult("ok", "", 0, 70.0)
            if "'fast'" in text:
                return RunResult("ok", "", 0, 25.0)
            if "'broken_tail'" in text:
                return RunResult("WRONG", "", 0, 10.0)
            return RunResult("ok", "", 0, 50.0)

        agent._runtime.run = fake_measure
        responses = [
            # Step 1: edit -> slow regression (70s vs 50s) -> must NOT commit, must keep edits!
            CompletionResult(content=None, tool_calls=[
                {"id": "t1", "name": "edit_file", "arguments": {"path": "hot.py", "search": "'base'", "replace": "'slow'"}},
                {"id": "t2", "name": "run_target", "arguments": {}},
            ]),
            # Step 2: refine in place (slow -> fast = 25s) -> MUST auto-commit as v1!
            CompletionResult(content=None, tool_calls=[
                {"id": "t3", "name": "edit_file", "arguments": {"path": "hot.py", "search": "'slow'", "replace": "'fast'"}},
                {"id": "t4", "name": "run_target", "arguments": {}},
            ]),
            # Step 3: try another speculative edit that fails validation, then stop cleanly.
            # Uncommitted edit MUST auto-rollback to v1 ('fast') on exit!
            CompletionResult(content=None, tool_calls=[
                {"id": "t5", "name": "edit_file", "arguments": {"path": "hot.py", "search": "'fast'", "replace": "'broken_tail'"}},
                {"id": "t6", "name": "run_target", "arguments": {}},
            ]),
            CompletionResult(content="Finished at verified checkpoint v1 (25.0s, 2.0x speedup)."),
        ]
        agent._complete_with_progress = AsyncMock(side_effect=responses)

        await agent.run()

        assert agent._state.accepted_changes == 1
        assert agent._state.best_time_s == 25.0
        # Final disk state MUST be v1 ('fast'), NOT 'broken_tail'!
        assert hot.read_text(encoding="utf-8") == "MODE = 'fast'\n"
        # Pre-existing user file untouched!
        assert untouched.read_text(encoding="utf-8") == "keep me\n"
        # Checkpoint saved with flexible_exploration=True and best_time_s=25.0
        cp = agent._artifacts.read_checkpoint()
        assert cp["config"]["flexible_exploration"] is True
        assert cp["agent"]["state"]["best_time_s"] == 25.0

    asyncio.run(scenario())


def test_flexible_trailing_ledger_tracks_checkpoints_dirty_files_reverts_and_resume(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        hot = tmp_path / "hot.py"
        hot.write_text("MODE = 'base'\n", encoding="utf-8")

        cmd = CommandSpec((sys.executable, "-c", "print('ok')"))
        plan = ExecutionPlan(target="hot.py", run=cmd, measurement_plan=MeasurementPlan((cmd,)))
        contract = SessionContract(plan=plan, mode=OptimizationMode.RUNTIME, objective="1.5x speedup")

        agent = Agent(
            target="hot.py",
            project_dir=tmp_path,
            session_contract=contract,
            benchmark_runs=1,
            initial_baseline=RunResult("ok", "", 0, 60.0),
            flexible_exploration=True,
        )

        async def fake_measure(repeat: int = 1) -> RunResult:
            text = hot.read_text(encoding="utf-8")
            if "'v1'" in text:
                return RunResult("ok", "", 0, 35.0)  # 1.71x -> beats 1.5x objective
            if "'slow'" in text:
                return RunResult("ok", "", 0, 42.0)  # slower than v1
            return RunResult("ok", "", 0, 60.0)

        agent._runtime.run = fake_measure
        seen_ledgers: list[str] = []
        responses = [
            # Turn 1: win & commit v1 (35.0s, 1.71x, objective met).
            CompletionResult(content=None, tool_calls=[
                {"id": "t1", "name": "edit_file", "arguments": {"path": "hot.py", "search": "'base'", "replace": "'v1'"}},
                {"id": "t2", "name": "run_target", "arguments": {}},
            ]),
            # Turn 2: slow attempt #1 -> run_target rejected (dirty file stays in working tree).
            CompletionResult(content=None, tool_calls=[
                {"id": "t3", "name": "edit_file", "arguments": {"path": "hot.py", "search": "'v1'", "replace": "'slow'"}},
                {"id": "t4", "name": "run_target", "arguments": {}},
            ]),
            # Turn 3: revert slow attempt #1 (must deduplicate with turn 2's rejection, not double-count).
            CompletionResult(content=None, tool_calls=[
                {"id": "t5", "name": "revert_edits", "arguments": {}},
            ]),
            # Turn 4: attempt #2 -> edit & revert without run_target.
            CompletionResult(content=None, tool_calls=[
                {"id": "t6", "name": "edit_file", "arguments": {"path": "hot.py", "search": "'v1'", "replace": "'speculative2'"}},
                {"id": "t7", "name": "revert_edits", "arguments": {}},
            ]),
            # Turn 5: attempt #3 -> edit & revert without run_target (now 3 unaccepted since v1 + objective met).
            CompletionResult(content=None, tool_calls=[
                {"id": "t8", "name": "edit_file", "arguments": {"path": "hot.py", "search": "'v1'", "replace": "'speculative3'"}},
                {"id": "t9", "name": "revert_edits", "arguments": {}},
            ]),
            # Turn 6: should now see Progress Note in trailing ledger and stop cleanly.
            CompletionResult(content="Done at v1 (35.0s, 1.71x)."),
        ]
        response_iter = iter(responses)

        async def fake_complete(*args, **kwargs):
            messages = kwargs["messages"]
            seen_ledgers.append(messages[-1]["content"])
            return next(response_iter)

        agent._complete_with_progress = fake_complete
        await agent.run()

        assert len(seen_ledgers) == 6
        # Turn 1 (before edits): baseline 60.0s, clean tree.
        assert "[Session State Ledger — Mechanical Ground Truth]" in seen_ledgers[0]
        assert "Baseline: 60.0000s" in seen_ledgers[0]
        assert "(clean — matches v0)" in seen_ledgers[0]
        # Turn 2 (after v1 committed): v1 appears in Accepted Checkpoints with hot.py.
        assert "v1: 35.0000s (1.71x) [hot.py]" in seen_ledgers[1]
        assert "(clean — matches v1)" in seen_ledgers[1]
        # Turn 3 (after slow run_target rejected, before revert): hot.py is dirty & 42.0s logged.
        assert "Uncommitted Working-Tree Edits (since v1): hot.py" in seen_ledgers[2]
        assert "after v1: 42.0000s (not accepted) [hot.py]" in seen_ledgers[2]
        assert "Progress Note:" not in seen_ledgers[2]
        # Turn 4 (after revert of slow): deduplicated as "not accepted, reverted" and clean tree.
        assert "after v1: 42.0000s (not accepted, reverted) [hot.py]" in seen_ledgers[3]
        assert "(clean — matches v1)" in seen_ledgers[3]
        assert "Progress Note:" not in seen_ledgers[3]
        # Turn 6 (after 3 consecutive unaccepted/reverted attempts with objective met): Progress Note shown!
        assert "Progress Note: Objective is already met (v1 = 35.0000s) with 3 consecutive" in seen_ledgers[5]

        # Verify checkpoint persistence and restore of flexible ledger fields.
        cp = agent._artifacts.read_checkpoint()
        assert len(cp["agent"]["flexible_accepted_ledger"]) == 1
        assert len(cp["agent"]["flexible_rejected_ledger"]) == 3
        assert cp["agent"]["flexible_unaccepted_since_commit"] == 3

        resumed = Agent(
            target="hot.py",
            project_dir=tmp_path,
            session_contract=contract,
            benchmark_runs=1,
            session_artifacts=agent._artifacts,
            resume_checkpoint=cp,
            flexible_exploration=True,
        )
        resumed_ledger = resumed._build_flexible_status_ledger()
        assert "v1: 35.0000s (1.71x) [hot.py]" in resumed_ledger
        assert "after v1: 42.0000s (not accepted, reverted) [hot.py]" in resumed_ledger
        assert "Progress Note: Objective is already met" in resumed_ledger

    asyncio.run(scenario())
