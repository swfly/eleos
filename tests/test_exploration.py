import asyncio
import json
import sys
from unittest.mock import AsyncMock

import pytest

from eleos.core.agent import Agent
from eleos.core.branch_progress import BranchProgress
from eleos.core.exploration import Exploration
from eleos.engine.session import EngineSession
from eleos.llm.client import CompletionResult
from eleos.projects import CommandSpec, ExecutionPlan, MeasurementPlan, OptimizationMode, SessionContract
from eleos.shell.runner import RunResult


PLAN = {"action": "plan", "overview": "Input flows through scan and then emit.",
        "code_map": [{"path": "work", "symbol": "scan", "role": "input traversal", "flow": "sends rows to emit"}],
        "directions": [{"title": "Traversal", "question": "Can the scan use fewer operations?",
                        "prediction": "Cost follows the number of visited rows."},
                       {"title": "Output", "question": "Is the output stage material?",
                        "prediction": "Cost follows the volume written."}]}


def experiment(direction, method, variant, kind="diagnose"):
    return {"action": "experiment", "direction": direction, "method": method,
            "variant": variant, "control": "current baseline", "check": "compare identical work", "kind": kind}


def close(direction, session, evidence):
    row = {"action": "close_direction", "direction": direction, "conclusion": "Evidence rules out further gain.",
           "status": "resolved", "evidence": [evidence]}
    if session:
        row.update(action="close_method", session=session)
    return row


def test_only_first_open_direction_can_run_or_close_even_with_shared_evidence(tmp_path):
    (tmp_path / "work").write_text("one")
    tree = Exploration()
    def apply(row, n=1):
        return tree.apply(json.dumps(row), tmp_path, n, 0)
    apply(PLAN)
    assert tree.current.id == "D1" and "D2" not in tree.context()
    with pytest.raises(ValueError, match="Required direction: D1"):
        apply(experiment("D2", "Writes", "short writes"))
    apply(experiment("D1", "Scan cost", "count rows"))
    tree.record(1, "diagnosed", "one scan", None)
    with pytest.raises(ValueError, match="Required direction: D1"):
        apply(close("D2", None, 1))
    apply({**close("D1", "D1.S1", 1), "findings": [
        {"direction": "D2", "experiment": 1, "implication": "The scan emits one row."}]})
    apply(close("D1", None, 1))
    assert tree.current.id == "D2" and not tree.finished
    with pytest.raises(ValueError, match="focused experiment"):
        apply(close("D2", None, 1))
    apply(experiment("D2", "Writes", "inspect the single output"), 2)
    tree.record(2, "diagnosed", "confirmed single write", None)
    with pytest.raises(ValueError, match="Include evidence"):
        apply(close("D2", "D2.S1", 1))
    apply({**close("D2", "D2.S1", 2), "evidence": [1, 2]})
    apply(close("D2", None, 2))
    assert tree.finished and tree.current is None


def test_old_checkpoint_preserves_interrupted_trial_and_reopens_unvisited_direction(tmp_path):
    (tmp_path / "work").write_text("one")
    tree = Exploration(legacy_through=2)
    tree.apply(json.dumps(PLAN), tmp_path, 3, 0)
    tree.apply(json.dumps(experiment("D1", "Inspect", "count rows")), tmp_path, 3, 0)
    snapshot = tree.snapshot()
    snapshot.update(schema=2, active_direction_id="D2")
    first, later = snapshot["directions"]
    later["sessions"] = first.pop("sessions")
    first.update(sessions=[], status="resolved", evidence=[1], conclusion="Old shared finding")
    restored = Exploration.restore(snapshot)
    restored.record(3, "inconclusive", "interrupted", None)
    assert restored.current.id == "D1" and restored.current.findings == {1: "Old shared finding"}
    assert restored.directions[1].method.experiments[0].status == "inconclusive"
    assert Exploration.restore(json.loads(json.dumps(restored.snapshot()))).snapshot() == restored.snapshot()


def test_stalled_experiments_hand_back_control_without_claiming_resolution(tmp_path):
    (tmp_path / "work").write_text("one")
    tree = Exploration()
    tree.apply(json.dumps(PLAN), tmp_path, 1, 0)
    for n, method in enumerate(["first", "first", "second", "second"], 1):
        action = experiment("D1", method, f"variant {n}")
        trial = tree.apply(json.dumps(action), tmp_path, n, 0)
        trial.stalled = True
        tree.record(n, "inconclusive", "repeated after warning", None)
        if n == 1:
            with pytest.raises(ValueError, match="stalled"):
                tree.apply(json.dumps(action), tmp_path, 2, 0)
        tree = Exploration.restore(json.loads(json.dumps(tree.snapshot())))
    assert tree.directions[0].status == "inconclusive"
    assert tree.directions[0].evidence == [1, 2, 3, 4]
    assert tree.current.id == "D2" and not tree.finished


def test_distinct_observations_can_continue_and_repeated_shell_output_is_detected():
    progress = BranchProgress()
    for i in range(150):
        progress.observe("read_file", {"path": "work"}, f"row {i}")
        assert progress.review() is None
    decisions = []
    for i in range(80):
        result = json.dumps({"stdout": "unchanged", "exit_code": 0, "wall_time_s": i, "full_output": {"execution": str(i)}})
        progress.observe("run_shell", {"command": "inspect"}, result)
        review = progress.review()
        if review:
            decisions.append(review[0])
            if review[0] == "yield":
                break
    assert decisions == ["warn", "yield"]
    progress.observe("edit_file", {"path": "work"}, "OK")
    assert not progress.warned and not progress.window
    for i in range(30):
        progress.observe("recall_tool_result", {"result_index": 5, "offset": i * 1000}, json.dumps({"text": "slice"}))
        assert progress.review() is None
    for i in range(30):
        progress.observe("read_file", {"path": "work"}, "same")
        if progress.review():
            break
    assert progress.warned
    progress.observe("run_diagnostic", {"action": "experiment"}, "{}")
    assert not progress.warned and not progress.window
    for i in range(30):
        progress.observe("read_file", {"path": "work"}, "same")
        if progress.review():
            break
    assert progress.warned
    progress.observe("run_target", {}, "{}")
    assert not progress.warned and not progress.window


def test_branch_repetition_rolls_back_and_next_direction_runs(tmp_path):
    async def scenario():
        file = tmp_path / "work"
        file.write_text("before")
        cmd = CommandSpec((sys.executable, "-c", "print('ok')"))
        plan = ExecutionPlan(target="work", run=cmd, measurement_plan=MeasurementPlan((cmd,)))
        agent = Agent(target="work", project_dir=tmp_path, session_contract=SessionContract(
            plan=plan, mode=OptimizationMode.RUNTIME, objective="2x speedup"),
            benchmark_runs=1, initial_baseline=RunResult("ok", "", 0, 10.0))
        def action(row):
            return CompletionResult(content=json.dumps(row))
        def call(name, args, index):
            return {"id": f"tool-{index}", "name": name, "arguments": args}
        def reads(batch):
            return CompletionResult(content=None, tool_calls=[
                call("read_file", {"path": "work"}, f"{batch}-{i}") for i in range(8)])
        responses = [
            reads(0), action(PLAN), action(experiment("D1", "Scan", "inspect traversal")),
            CompletionResult(content=None, tool_calls=[call("edit_file", {
                "path": "work", "search": "before", "replace": "temporary"}, "edit")]),
            *(reads(i) for i in range(1, 7)),
            action({**close("D1", "D1.S1", 1), "status": "inconclusive", "remaining": "Missing live trace"}),
            action({**close("D1", None, 1), "status": "inconclusive", "remaining": "Trace must be regenerated"}),
            action(experiment("D2", "Writes", "inspect output shape")), reads(7),
            CompletionResult(content="RESULT:\nstatus: diagnosed\ndescription: Output contains one row."),
            action(close("D2", "D2.S1", 2)), action(close("D2", None, 2)),
        ]
        async def fail_fast(error, _state):
            raise error
        agent._wait_for_provider_resume = fail_fast
        agent._complete_with_progress = AsyncMock(side_effect=responses)
        await agent.run()
        assert agent._complete_with_progress.await_count == len(responses)
        assert file.read_text() == "before" and agent._state.accepted_changes == 0
        a, b = agent._exploration.directions
        assert a.sessions[0].experiments[0].stalled
        assert a.status == "inconclusive" and b.status == "resolved" and agent._exploration.finished
    asyncio.run(scenario())


def test_method_sessions_keep_small_variants_and_reject_cross_direction_evidence(tmp_path):
    (tmp_path / "work").write_text("one")
    tree = Exploration()

    def apply(row, sequence=1):
        return tree.apply(json.dumps(row), tmp_path, sequence, 0)

    apply(PLAN)
    apply({**experiment("D1", "Scan width", "width 4"), "alternatives": ["width 8", "width 16"]})
    tree.record(1, "falsified", "slower", 9.0)
    with pytest.raises(ValueError, match="active method"):
        apply(experiment("D1", "another method", "step 2"), 2)
    apply(experiment("D1", "Scan width", "width 8"), 2)
    tree.record(2, "falsified", "still slower", 9.1)
    with pytest.raises(ValueError, match="outstanding variants"):
        apply(close("D1", "D1.S1", 2))
    apply({**close("D1", "D1.S1", 2), "ruled_out": [
        {"variant": "width 16", "evidence": 2, "reason": "only eight elements are active"}]})
    apply(experiment("D1", "Index lookup", "dense index"), 3)
    tree.record(3, "diagnosed", "index cost dominates", None)
    apply(close("D1", "D1.S2", 3))
    apply(close("D1", None, 2))
    apply(experiment("D2", "Output size", "fewer writes"), 4)
    tree.record(4, "inconclusive", "interrupted", None)
    with pytest.raises(ValueError, match="belonging"):
        apply(close("D2", "D2.S1", 2))
    with pytest.raises(ValueError, match="cannot establish"):
        apply(close("D2", "D2.S1", 4))
    restored = Exploration.restore(tree.snapshot())
    assert restored.current.method.id == "D2.S1"
    assert restored.directions[0].sessions[0].experiments[1].variant == "width 8"
    assert "changed;" not in restored.map_context(tmp_path)
    (tmp_path / "work").write_text("different")
    assert "changed;" in restored.map_context(tmp_path)


def test_real_agent_resumes_plan_and_continues_after_target_to_finish_tree(tmp_path):
    async def scenario():
        file = tmp_path / "work"
        file.write_text("before")
        cmd = CommandSpec((sys.executable, "-c", "print('ok')"))
        plan = ExecutionPlan(target="work", run=cmd, measurement_plan=MeasurementPlan((cmd,)))
        contract = SessionContract(plan=plan, mode=OptimizationMode.RUNTIME, objective="2x speedup")
        a = Agent(target="work", project_dir=tmp_path, session_contract=contract, benchmark_runs=1,
                  initial_baseline=RunResult("ok", "", 0, 10.0))
        def action(row):
            return CompletionResult(content=json.dumps(row))
        def calls(*rows):
            return CompletionResult(content=None, tool_calls=[
                {"id":name, "name":name, "arguments":args} for name, args in rows
            ])
        a._complete_with_progress = AsyncMock(side_effect=[
            calls(("read_file", {"path":"work"})), action(PLAN),
            action(experiment("D1", "Traversal cost", "smoke check")), asyncio.CancelledError(),
        ])
        with pytest.raises(asyncio.CancelledError):
            await a.run()
        resumed = await EngineSession.from_archive(tmp_path, a.session_id).prepare()
        assert resumed._exploration.current.method.experiments[0].status == "inconclusive"
        replies = [
            action({**experiment("D1", "Traversal cost", "replace scan", "optimize"),
                    "reason": "Try a controlled change after the interrupted scan probe."}),
            calls(("edit_file", {"path":"work","search":"before","replace":"after"}), ("run_target", {})),
            CompletionResult(content="RESULT:\nstatus: verified\ndescription: scan improved"),
            calls(("apply_candidate", {"candidate_id":"candidate-0001"}), ("run_target", {})),
            CompletionResult(content="LESSONS: cheaper scan\nOBJECTIVE_MET"),
            action(close("D1", "D1.S1", 2)), action(close("D1", None, 2)),
            action({**experiment("D2", "Output census", "inspect write count"),
                    "findings": [{"direction": "D2", "experiment": 2,
                                  "implication": "Compare output on the faster committed scan."}]}),
            CompletionResult(content="RESULT:\nstatus: diagnosed\ndescription: single output write"),
            action(close("D2", "D2.S1", 3)), action(close("D2", None, 3)),
        ]
        async def measure(repeat=1):
            return RunResult("ok", "", 0, 4.0 if file.read_text() == "after" else 10.0)
        async def fail_fast(error, _state):
            raise error
        resumed._wait_for_provider_resume = fail_fast
        resumed._runtime.run = measure
        resumed._complete_with_progress = AsyncMock(side_effect=replies)
        await resumed.run()
        assert resumed._complete_with_progress.await_count == len(replies)
        assert file.read_text() == "after" and resumed._state.best_time_s == 4.0
        tree = resumed._artifacts.read_checkpoint()["agent"]["exploration"]
        first, second = tree["directions"]
        assert first["status"] == second["status"] == "resolved"
        assert first["sessions"][0]["experiments"][1]["integration"] == "committed"
        assert second["sessions"][0]["experiments"][0]["baseline_version"] == 1
        assert second["findings"]["2"] == "Compare output on the faster committed scan."
        assert resumed._artifacts.read_json("code-map.json")["overview"] == PLAN["overview"]
        for req in resumed._complete_with_progress.await_args_list:
            if req.kwargs["state_name"] == "branch":
                assert "sends rows to emit" in str(req.kwargs["messages"])
        assert "D2.S1" in (resumed._artifacts.session_dir / "report.md").read_text(encoding="utf-8")
    asyncio.run(scenario())


def test_planning_progress_nudges_on_repeated_file_reads_not_distinct_reads():
    from eleos.core.branch_progress import PlanningProgress

    progress = PlanningProgress()
    # Reading distinct files across a codebase must never trigger a planning nudge.
    for i in range(15):
        progress.observe("read_file", {"path": f"src/file_{i}.cpp", "offset": 0}, f"content-{i}")
        assert progress.review() is None

    # Repeatedly re-reading the same file (even at different offsets) triggers a nudge.
    nudge = None
    for i in range(PlanningProgress.path_read_threshold):
        progress.observe("read_file", {"path": "src/hot.cpp", "offset": i * 50}, f"slice-{i}")
        nudge = progress.review()
    assert nudge is not None and "src/hot.cpp" in nudge
    # Window resets cleanly after a nudge without forcing termination.
    assert progress.review() is None


def test_branch_progress_detects_overlapping_read_file_churn():
    progress = BranchProgress()
    # Sequential non-overlapping slices of a large file are fresh progress.
    for i in range(30):
        offset = i * 50
        lines = "\n".join(f"{offset + j}: line" for j in range(50))
        progress.observe("read_file", {"path": "src/big.cpp", "offset": offset, "limit": 50}, lines)
        assert progress.review() is None

    # Re-reading overlapping line ranges of the same file without editing triggers warn then yield.
    decisions = []
    for i in range(60):
        offset = 100 + (i % 5) * 4
        lines = "\n".join(f"{offset + j}: line" for j in range(50))
        progress.observe("read_file", {"path": "src/big.cpp", "offset": offset, "limit": 50}, lines)
        review = progress.review()
        if review:
            decisions.append(review[0])
            if review[0] == "yield":
                break
    assert decisions == ["warn", "yield"]


def test_code_map_allows_read_only_external_reference_anchors(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "work.cpp").write_text("int work() { return 1; }\n")
    ref_dir = tmp_path / "external_ref"
    ref_dir.mkdir()
    ref_file = ref_dir / "ref_pipeline.cpp"
    ref_file.write_text("int ref() { return 2; }\n")

    plan = {
        "action": "plan",
        "overview": "Compare project work against external reference.",
        "code_map": [
            {"path": "work.cpp", "symbol": "work", "role": "target", "flow": "runs hot loop"},
            {"path": ref_file.as_posix(), "symbol": "ref", "role": "reference", "flow": "faster structure"},
        ],
        "directions": [
            {"title": "Pipeline structure", "question": "Does reference structure cut overhead?", "prediction": "Fewer stages."},
        ],
    }
    tree = Exploration()
    tree.apply(json.dumps(plan), project, 1, 0, reads={"work.cpp", ref_file.as_posix()})
    rendered = tree.map_context(project)
    assert "work.cpp · work:" in rendered
    assert "[external reference]" in rendered
    assert ref_file.resolve().as_posix() in rendered


def test_add_direction_insert_next_schedules_dominant_mechanism_next(tmp_path):
    (tmp_path / "work").write_text("one")
    tree = Exploration()
    tree.apply(json.dumps(PLAN), tmp_path, 1, 0)
    assert [d.id for d in tree.directions] == ["D1", "D2"]
    tree.apply(json.dumps({
        "action": "add_direction",
        "insert_next": True,
        "directions": [{
            "title": "Dominant hot state shrink",
            "question": "Does shrinking hot per-item state cut time?",
            "prediction": "Hot stage drops by >30%.",
        }],
    }), tmp_path, 1, 0)
    assert [d.id for d in tree.directions] == ["D1", "D3", "D2"]
    assert tree.current.id == "D1"
    tree.apply(json.dumps(experiment("D1", "Scan", "count rows")), tmp_path, 1, 0)
    tree.record(1, "diagnosed", "small cost", None)
    tree.apply(json.dumps(close("D1", "D1.S1", 1)), tmp_path, 1, 0)
    tree.apply(json.dumps(close("D1", None, 1)), tmp_path, 1, 0)
    assert tree.current.id == "D3"
