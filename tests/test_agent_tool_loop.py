from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock

from eleos.core.agent import Agent, BranchResult, _bounded_recent_context
from eleos.core.candidates import CandidateStore
from eleos.core.conversation import Conversation
from eleos.core.hypotheses import HypothesisRecord
from eleos.core.session_artifacts import SessionArtifacts
from eleos.core.source_manager import SourceManager
from eleos.core.user_input import UserInputMailbox
from eleos.llm.client import (
    CompletionResult,
    ProviderRequestProgress,
    ProviderStreamProgress,
    ProviderUnavailableError,
)
from eleos.messages import AgentState, OptimizationState
from eleos.projects import CommandSpec, ExecutionPlan, MeasurementPlan, OptimizationMode, SessionGoal
from eleos.shell.runner import RunResult


def test_recent_context_is_bounded_and_keeps_newest_session_outcomes() -> None:
    items = [f"outcome-{index} " + ("x" * 900) for index in range(20)]

    rendered = _bounded_recent_context(items, max_items=4, max_chars=3_000)

    assert "older item(s) omitted" in rendered
    assert "outcome-19" in rendered
    assert "outcome-0" not in rendered
    assert rendered.count("outcome-") <= 4
    assert len(rendered) < 3_200


class _ScriptedLLM:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def complete(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return CompletionResult(
                content=None,
                tool_calls=[{
                    "id": "read-1",
                    "name": "read_file",
                    "arguments": {"path": "CMakeLists.txt"},
                }],
            )
        return CompletionResult(
            content=(
                "DIRECTIONS:\n"
                "1. target graph — measured compiler evidence — split target — "
                "expected impact: high"
            )
        )


class _MalformedSynthesisLLM:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def complete(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return CompletionResult(
                content=None,
                tool_calls=[{
                    "id": "read-1",
                    "name": "read_file",
                    "arguments": {"path": "CMakeLists.txt"},
                }],
            )
        if len(self.requests) == 2:
            return CompletionResult(
                content=(
                    '<tool_calls><invoke name="read_file">more</invoke></tool_calls>\n'
                    "DIRECTIONS:\n- vague"
                )
            )
        return CompletionResult(content=(
            "DIRECTIONS:\n"
            "1. target graph — build evidence — split the dependency edge — "
            "expected impact: medium"
        ))


class _BranchSummaryLLM:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def complete(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return CompletionResult(
                content="Inspecting the relevant source before deciding.",
                tool_calls=[{
                    "id": "read-1",
                    "name": "read_file",
                    "arguments": {"path": "main.py"},
                }],
            )
        return CompletionResult(content=(
            "RESULT:\nstatus: failure\n"
            "description: the branch budget ended without a source change"
        ))


class _DiagnosticSummaryLLM:
    def __init__(self, status: str = "diagnosed") -> None:
        self.requests: list[dict] = []
        self.status = status

    async def complete(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) > 1:
            raise AssertionError("branch should have closed without another request")
        return CompletionResult(content=(
            f"RESULT:\nstatus: {self.status}\n"
            "description: traversal accounts for 8% of the measured region, "
            "so eliminating half cannot reach the objective"
        ))


class _StrategySummaryLibrary:
    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def session_ledger(self, _session_id: str, limit: int | None = 16) -> list[dict]:
        return self.records if limit is None else self.records[-limit:]


class _Executor:
    _run_target_called = False

    async def execute(self, _tool_call):
        return "add_library(core core.cpp)"


class _InvalidRunLLM:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def complete(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return CompletionResult(
                content=None,
                tool_calls=[{
                    "id": "run-1",
                    "name": "run_target",
                    "arguments": {},
                }],
            )
        return CompletionResult(content=(
            "RESULT:\nstatus: failure\n"
            "description: verification failed"
        ))


class _InvalidRunExecutor:
    def __init__(self) -> None:
        self._run_target_called = False
        self._last_run_valid = None

    async def execute(self, _tool_call):
        self._run_target_called = True
        self._last_run_valid = False
        return '{"verification_passed": false, "measurement_usable": false}'


class _MissingLessonsLLM:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def complete(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return CompletionResult(
                content=None,
                tool_calls=[{
                    "id": "run-1",
                    "name": "run_target",
                    "arguments": {},
                }],
            )
        if len(self.requests) == 2:
            return CompletionResult(content="FINAL_TIME: 1.0")
        return CompletionResult(content=(
            "LESSONS: The candidates overlap; measure their combined effect before "
            "reusing either mechanism."
        ))


class _ValidRunExecutor:
    def __init__(self) -> None:
        self._run_target_called = False
        self._last_run_valid = None

    async def execute(self, _tool_call):
        self._run_target_called = True
        self._last_run_valid = True
        return '{"verification_passed": true, "measurement_usable": true}'


class _NoRunExecutor:
    def __init__(self) -> None:
        self._run_target_called = False
        self._last_run_valid = None
        self._last_run_result = None
        self.run_count = 0

    async def _run_target(self):
        self.run_count += 1
        raise AssertionError("unchanged branch must not run the target")


class _Events:
    async def emit(self, *_args, **_kwargs):
        return None


async def _noop(*_args, **_kwargs):
    return None


class AgentToolLoopTests(unittest.IsolatedAsyncioTestCase):
    def _strategy_agent(self, directory: str) -> Agent:
        command = CommandSpec(argv=("app",))
        return Agent(target="app", project_dir=Path(directory), execution_plan=ExecutionPlan(
            target="app", run=command, measurement_plan=MeasurementPlan(timed_commands=(command,)),
        ))

    async def test_strategy_hands_inline_blocker_to_candidate_without_another_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = self._strategy_agent(directory)
            direction = "Kind: optimize | compare indexed lookup against the current scan"
            note = "This session exposes neither `edit_file` nor `run_target()`."
            agent._executor.execute = AsyncMock()
            agent._complete_with_progress = AsyncMock(side_effect=[
                CompletionResult(content="BLOCKED: still investigating", tool_calls=[
                    {"id": "early", "name": "run_target", "arguments": {}},
                ]),
                CompletionResult(content=f"DIRECTIONS:\n\n1. {direction}. **BLOCKED:** {note}"),
            ])
            selected = await agent._strategize()
            self.assertEqual(selected, direction + ".")
            self.assertEqual(agent._complete_with_progress.await_count, 2)
            agent._executor.execute.assert_not_awaited()
            last_request = agent._complete_with_progress.await_args.kwargs["messages"]
            self.assertIn("tool_unavailable_in_phase", last_request[-1]["content"])
            self.assertIsNone(agent._blocked_reason)

    async def test_strategy_corrects_internal_blocker_and_accepts_external_decision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = self._strategy_agent(directory)
            agent._complete_with_progress = AsyncMock(side_effect=[
                CompletionResult(content="BLOCKED: run_target is not available in this phase."),
                CompletionResult(content="BLOCKED:\nreason: Required fixture is missing\nneeded: restore fixture"),
            ])
            self.assertIsNone(await agent._strategize())
            self.assertEqual(agent._complete_with_progress.await_count, 2)
            self.assertIn("execution branch", agent._complete_with_progress.await_args.kwargs["messages"][-1]["content"])
            self.assertEqual(agent._blocked_reason, "Required fixture is missing | Needed: restore fixture")
            self.assertEqual(
                agent._strategy_result("```text\nUNREACHABLE:\nreason: Fixed work already exceeds the target\n```"),
                ("UNREACHABLE", "Fixed work already exceeds the target"),
            )

    async def test_cited_probe_is_locatable_at_branch_entry_without_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = self._strategy_agent(directory)
            ref, sequence = agent._register_hypothesis("Instrument and verify one readback sample")
            agent._finish_hypothesis(ref, BranchResult(
                direction="Instrument and verify one readback sample", success=False,
                description="Smoke run passed. Paired workload still unmeasured.", outcome="diagnosed",
            ))
            agent._artifacts.append_jsonl("branch-provenance.jsonl", {
                "hypothesis_sequence": sequence, "outcome": "diagnosed",
                "edits": [{"path": "app", "search": "a", "replace": "b"},
                          {"path": "readback", "create": "source from the previous build"}],
            })
            agent._complete_with_progress = AsyncMock(return_value=CompletionResult(
                content=f"DIRECTIONS:\n1. Reuse #{sequence}'s readback to measure the paired workload",
            ))
            await agent._strategize()
            handoff = agent._trunk.messages[-1].content
            self.assertIn("Paired workload still unmeasured.", handoff)
            self.assertIn("edit_index=1 created readback", handoff)
            self.assertNotIn("source from the previous build", handoff)
            self.assertEqual(agent._complete_with_progress.await_count, 1)

    def test_repeated_blocker_is_detected_but_explicit_changed_condition_is_allowed(self) -> None:
        agent = object.__new__(Agent)
        agent._artifacts = SimpleNamespace(session_id="session")
        agent._hypothesis_library = SimpleNamespace(
            session_records=lambda _session_id, status=None: [HypothesisRecord(
                hypothesis_id="session-h0001",
                session_id="session",
                sequence=1,
                target="app",
                optimization_mode="runtime",
                objective="faster",
                direction="inspect scheduler stats CSV producer",
                status="blocked",
                description="the prepared workload did not reach the instrumented path",
                blocked_reason="the prepared workload did not reach the instrumented path",
            )]
        )

        repeated = Agent._repeated_blocker_for_direction(
            agent,
            "inspect scheduler stats CSV output path",
        )

        self.assertIsNotNone(repeated)
        self.assertFalse(Agent._declares_new_blocker_evidence(
            "inspect scheduler stats CSV output path"
        ))
        self.assertTrue(Agent._declares_new_blocker_evidence(
            "inspect scheduler stats CSV output path - New evidence: producer exists"
        ))

    async def test_strategize_includes_every_direction_summary_beyond_recent_window(
        self,
    ) -> None:
        records = [{
            "hypothesis_id": f"session-h{sequence:04d}",
            "sequence": sequence,
            "status": "falsified",
            "scope": "build",
            "fingerprint": f"fingerprint-{sequence}",
            "candidate_time_s": None,
            "description": f"detailed outcome {sequence}",
            "summary": f"semantic summary {sequence}",
        } for sequence in range(1, 22)]
        agent = object.__new__(Agent)
        agent._state = OptimizationState(baseline_time_s=10.0, best_time_s=9.0)
        agent._source_manager = SimpleNamespace(
            get_tracked_files=lambda: (),
            discovery_generation=0,
        )
        agent._discovery = SimpleNamespace(
            inventory=(),
            to_strategy_prompt=lambda: "contract provenance",
        )
        agent._hypothesis_library = _StrategySummaryLibrary(records)
        agent._artifacts = SimpleNamespace(session_id="session")
        agent._target = "target"
        agent._workload = "workload"
        agent._objective = "improve target"
        agent._hypothesis_history = []
        agent._integration_lessons = []
        agent._trunk = Conversation()
        agent._blocked_reason = None
        agent._update_state = _noop
        agent._log = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None
        agent._gap_description = lambda: "10% remaining"
        agent._format_profile_json = lambda: "(none)"
        agent._is_repair = lambda: False
        supplied_prompt = ""

        async def tool_loop(conversation: Conversation, _phase: str) -> str:
            nonlocal supplied_prompt
            supplied_prompt = conversation.messages[-1].content or ""
            return (
                "DIRECTIONS:\n"
                "1. inspect a distinct mechanism with new measured evidence"
            )

        agent._tool_loop = tool_loop

        direction = await Agent._strategize(agent)

        self.assertIsNotNone(direction)
        self.assertIn("#1 [falsified]: semantic summary 1", supplied_prompt)
        self.assertIn("#21 [falsified]: semantic summary 21", supplied_prompt)
        self.assertNotIn("detailed outcome 1", supplied_prompt)

    async def test_branch_blocker_returns_to_strategy_for_global_decision(
        self,
    ) -> None:
        agent = object.__new__(Agent)
        agent._state = OptimizationState(
            baseline_time_s=1.0,
            best_time_s=1.0,
        )
        agent._blocked_reason = None
        agent._pending_hypothesis_checkpoint = None
        strategy_calls = 0

        async def strategize():
            nonlocal strategy_calls
            strategy_calls += 1
            if strategy_calls == 1:
                return "Kind: diagnose | use the preferred observer"
            agent._blocked_reason = (
                "strategy found no remaining way to obtain the required evidence"
            )
            return None

        async def run_branch(_direction, _sequence):
            return BranchResult(
                direction="Kind: diagnose | use the preferred observer",
                success=False,
                description="preferred observer requires unavailable authority",
                outcome="blocked",
            )

        agent._objective_met = lambda: False
        agent._strategize = strategize
        agent._register_hypothesis = lambda _direction: ("hypothesis-1", 1)
        agent._mark_hypothesis_running = lambda _hypothesis_id: None
        agent._save_checkpoint = lambda: None
        agent._run_branch = run_branch
        agent._finish_hypothesis = lambda _hypothesis_id, _result: None
        agent._record_hypothesis_outcome = lambda _result: None
        agent._update_state = _noop
        agent._is_repair = lambda: False
        agent._log = _noop
        agent._write_report = _noop
        agent._write_cache_stats = _noop

        await Agent._run_strategy_cycle(agent)

        self.assertEqual(strategy_calls, 2)
        self.assertEqual(
            agent._blocked_reason,
            "strategy found no remaining way to obtain the required evidence",
        )
        self.assertEqual(agent._state.state, AgentState.BLOCKED)

    async def test_provider_failure_pauses_until_user_context_retries(self) -> None:
        class RecoveringLLM:
            def __init__(self) -> None:
                self.requests: list[dict] = []

            async def complete(self, **kwargs):
                self.requests.append(kwargs)
                if len(self.requests) == 1:
                    raise ProviderUnavailableError(3, ConnectionError("offline"))
                return CompletionResult(content=(
                    "DIRECTIONS:\n1. retry using the newly supplied endpoint evidence"
                ))

        agent = object.__new__(Agent)
        agent._llm = RecoveringLLM()
        agent._LLM_PROGRESS_INTERVAL_S = 10
        agent._user_input = UserInputMailbox()
        agent._direction_reject_event = asyncio.Event()
        agent._active_direction = None
        agent._direction_rejection_reason = ""
        agent._trunk = Conversation()
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._executor = _Executor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        conversation = Conversation()
        task = asyncio.create_task(Agent._tool_loop(agent, conversation, "strategize"))
        while not getattr(agent, "_provider_waiting", False):
            await asyncio.sleep(0)
        self.assertFalse(task.done())
        Agent.add_user_context(agent, "the endpoint is back; preserve this fact")
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("DIRECTIONS", response or "")
        self.assertEqual(len(agent._llm.requests), 2)
        retry_prompt = str(agent._llm.requests[1]["messages"])
        self.assertIn("endpoint is back", retry_prompt)

    async def test_generic_llm_error_pauses_until_user_input_retries(self) -> None:
        class RecoveringLLM:
            def __init__(self) -> None:
                self.requests: list[dict] = []

            async def complete(self, **kwargs):
                self.requests.append(kwargs)
                if len(self.requests) == 1:
                    raise RuntimeError("temporary API failure")
                return CompletionResult(content=(
                    "DIRECTIONS:\n1. retry using the newly supplied endpoint evidence"
                ))

        agent = object.__new__(Agent)
        agent._llm = RecoveringLLM()
        agent._LLM_PROGRESS_INTERVAL_S = 10
        agent._user_input = UserInputMailbox()
        agent._direction_reject_event = asyncio.Event()
        agent._active_direction = None
        agent._direction_rejection_reason = ""
        agent._trunk = Conversation()
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._executor = _Executor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        task = asyncio.create_task(
            Agent._tool_loop(agent, Conversation(), "strategize")
        )
        while not getattr(agent, "_provider_waiting", False):
            await asyncio.sleep(0)
        Agent.add_user_context(agent, "the API is available again")
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("DIRECTIONS", response or "")
        self.assertEqual(len(agent._llm.requests), 2)

    async def test_continue_resumes_provider_without_adding_prompt_context(self) -> None:
        agent = object.__new__(Agent)
        agent._provider_waiting = True
        agent._provider_resume_event = asyncio.Event()
        self.assertTrue(Agent.resume_provider(agent))
        self.assertTrue(agent._provider_resume_event.is_set())

    async def test_user_context_waits_for_next_request_without_cancelling(self) -> None:
        class ContextAwareLLM:
            def __init__(self) -> None:
                self.requests: list[dict] = []
                self.started = asyncio.Event()
                self.release = asyncio.Event()
                self.cancelled = asyncio.Event()

            async def complete(self, **kwargs):
                self.requests.append(kwargs)
                if len(self.requests) == 1:
                    self.started.set()
                    try:
                        await self.release.wait()
                    except asyncio.CancelledError:
                        self.cancelled.set()
                        raise
                    return CompletionResult(
                        content=None,
                        tool_calls=[{
                            "id": "read-1",
                            "name": "read_file",
                            "arguments": {"path": "CMakeLists.txt"},
                        }],
                    )
                return CompletionResult(content=(
                    "DIRECTIONS:\n"
                    "1. use the supplied ownership fact before editing"
                ))

        agent = object.__new__(Agent)
        agent._llm = ContextAwareLLM()
        agent._LLM_PROGRESS_INTERVAL_S = 10
        agent._user_input = UserInputMailbox()
        agent._direction_reject_event = asyncio.Event()
        agent._active_direction = None
        agent._direction_rejection_reason = ""
        agent._trunk = Conversation()
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._executor = _Executor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        conversation = Conversation()
        task = asyncio.create_task(
            Agent._tool_loop(agent, conversation, "strategize")
        )
        await agent._llm.started.wait()
        Agent.add_user_context(agent, "the plug-in binary is built separately")
        await asyncio.sleep(0)

        self.assertFalse(task.done())
        self.assertFalse(agent._llm.cancelled.is_set())
        agent._llm.release.set()
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("DIRECTIONS:", response or "")
        self.assertFalse(agent._llm.cancelled.is_set())
        self.assertEqual(len(agent._llm.requests), 2)
        second_prompt = "\n".join(
            message["content"] or ""
            for message in agent._llm.requests[1]["messages"]
        )
        self.assertIn("plug-in binary is built separately", second_prompt)
        self.assertIn("plug-in binary is built separately", str(agent._trunk.messages))

    async def test_user_context_does_not_cancel_active_tool_execution(self) -> None:
        class ToolThenAnswerLLM:
            def __init__(self) -> None:
                self.requests: list[dict] = []

            async def complete(self, **kwargs):
                self.requests.append(kwargs)
                if len(self.requests) == 1:
                    return CompletionResult(content=None, tool_calls=[{
                        "id": "read-1",
                        "name": "read_file",
                        "arguments": {"path": "CMakeLists.txt"},
                    }])
                return CompletionResult(content=(
                    "DIRECTIONS:\n1. use the queued build ownership evidence"
                ))

        class BlockingExecutor:
            def __init__(self) -> None:
                self.started = asyncio.Event()
                self.release = asyncio.Event()
                self.cancelled = False

            async def execute(self, _tool_call):
                self.started.set()
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
                return "tool completed"

        agent = object.__new__(Agent)
        agent._llm = ToolThenAnswerLLM()
        agent._LLM_PROGRESS_INTERVAL_S = 10
        agent._user_input = UserInputMailbox()
        agent._direction_reject_event = asyncio.Event()
        agent._active_direction = None
        agent._direction_rejection_reason = ""
        agent._trunk = Conversation()
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._executor = BlockingExecutor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        conversation = Conversation()
        task = asyncio.create_task(Agent._tool_loop(agent, conversation, "strategize"))
        await agent._executor.started.wait()
        Agent.add_user_context(agent, "the generated library owns this symbol")
        await asyncio.sleep(0)

        self.assertFalse(task.done())
        self.assertFalse(agent._executor.cancelled)
        agent._executor.release.set()
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("DIRECTIONS:", response or "")
        self.assertFalse(agent._executor.cancelled)
        self.assertIn(
            "the generated library owns this symbol",
            str(agent._llm.requests[1]["messages"]),
        )

    async def test_user_reject_cancels_and_rolls_back_active_branch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("original\n", encoding="utf-8")
            manager = SourceManager(root)
            started = asyncio.Event()

            agent = object.__new__(Agent)
            agent._source_manager = manager
            agent._artifacts = SessionArtifacts(root, {"objective": "test rollback"})
            agent._active_direction = None
            agent._direction_rejection_reason = ""
            agent._direction_reject_event = asyncio.Event()
            agent._log = _noop
            agent._log_transcript = lambda *_args, **_kwargs: None

            async def active_branch(_direction, _sequence):
                self.assertEqual(
                    manager.apply_edit("main.py", "original", "candidate"), "OK"
                )
                started.set()
                await Agent._await_rejectable(agent, asyncio.sleep(10))
                raise AssertionError("rejected branch continued")

            agent._run_active_branch = active_branch
            task = asyncio.create_task(
                Agent._run_branch(agent, "unsafe ownership rewrite", 1)
            )
            await started.wait()

            rejected = Agent.reject_current_direction(agent, "wrong binary")
            result = await asyncio.wait_for(task, timeout=1)

            self.assertEqual(rejected, "unsafe ownership rewrite")
            self.assertFalse(result.success)
            self.assertEqual(
                result.description, "direction rejected by user: wrong binary"
            )
            self.assertEqual(source.read_text(encoding="utf-8"), "original\n")
            self.assertFalse(manager.branch_active)
            provenance = (
                agent._artifacts.session_dir / "branch-provenance.jsonl"
            ).read_text(encoding="utf-8")
            self.assertIn('"outcome": "rejected_by_user"', provenance)
            self.assertIn('"unified_diff":', provenance)
            self.assertIn("candidate", provenance)

    async def test_user_finish_cancels_and_rolls_back_active_branch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("original\n", encoding="utf-8")
            manager = SourceManager(root)
            started = asyncio.Event()

            agent = object.__new__(Agent)
            agent._source_manager = manager
            agent._artifacts = SessionArtifacts(root, {"objective": "test finish"})
            agent._active_direction = None
            agent._direction_rejection_reason = ""
            agent._direction_reject_event = asyncio.Event()
            agent._log = _noop
            agent._log_transcript = lambda *_args, **_kwargs: None

            async def active_branch(_direction, _sequence):
                self.assertEqual(
                    manager.apply_edit("main.py", "original", "candidate"), "OK"
                )
                started.set()
                await Agent._await_rejectable(agent, asyncio.sleep(10))
                raise AssertionError("finished branch continued")

            agent._run_active_branch = active_branch
            task = asyncio.create_task(
                Agent._run_branch(agent, "unfinished rewrite", 1)
            )
            await started.wait()

            active = Agent.request_finish(agent, "enough evidence")
            result = await asyncio.wait_for(task, timeout=1)

            self.assertEqual(active, "unfinished rewrite")
            self.assertFalse(result.success)
            self.assertEqual(result.outcome, "stopped_by_user")
            self.assertIn("enough evidence", result.description)
            self.assertEqual(source.read_text(encoding="utf-8"), "original\n")
            self.assertFalse(manager.branch_active)
            provenance = (
                agent._artifacts.session_dir / "branch-provenance.jsonl"
            ).read_text(encoding="utf-8")
            self.assertIn('"outcome": "stopped_by_user"', provenance)

    async def test_provider_wait_emits_progress_heartbeats(self) -> None:
        class SlowLLM:
            async def complete(self, **_kwargs):
                await asyncio.sleep(0.035)
                return CompletionResult(content="done")

        agent = object.__new__(Agent)
        agent._llm = SlowLLM()
        agent._LLM_PROGRESS_INTERVAL_S = 0.01
        agent._log = AsyncMock()

        result = await agent._complete_with_progress(
            state_name="branch",
            request_sequence=1,
            model="test",
            messages=[],
        )

        self.assertEqual(result.content, "done")
        self.assertGreaterEqual(agent._log.await_count, 2)
        self.assertIn(
            "waiting for the provider POST to return",
            agent._log.await_args_list[0].args[0],
        )

    async def test_provider_progress_distinguishes_open_stream_from_pending_post(self) -> None:
        agent = object.__new__(Agent)

        class OpenStreamLLM:
            async def complete(self, **_kwargs):
                agent._provider_request_progress(ProviderRequestProgress(
                    attempt=1,
                    stage="post_started",
                    elapsed_s=0.0,
                ))
                await asyncio.sleep(0.005)
                agent._provider_request_progress(ProviderRequestProgress(
                    attempt=1,
                    stage="post_completed",
                    elapsed_s=0.004,
                    streaming=True,
                ))
                await asyncio.sleep(0.03)
                return CompletionResult(content="done")

        agent._llm = OpenStreamLLM()
        agent._LLM_PROGRESS_INTERVAL_S = 0.01
        agent._log = AsyncMock()

        await agent._complete_with_progress(
            state_name="branch",
            request_sequence=1,
            model="test",
            messages=[],
        )

        messages = [call.args[0] for call in agent._log.await_args_list]
        self.assertTrue(any(
            "has an open provider response stream" in item for item in messages
        ))
        self.assertTrue(any("POST returned at 0.00s" in item for item in messages))

    async def test_provider_progress_reports_active_stream_chunks(self) -> None:
        agent = object.__new__(Agent)

        class StreamingLLM:
            async def complete(self, **_kwargs):
                agent._provider_request_progress(ProviderRequestProgress(
                    attempt=1,
                    stage="post_completed",
                    elapsed_s=0.003,
                    streaming=True,
                ))
                await asyncio.sleep(0.005)
                agent._provider_stream_progress(ProviderStreamProgress(
                    attempt=1,
                    chunk_count=1,
                    elapsed_s=0.004,
                    post_elapsed_s=0.003,
                    stream_elapsed_s=0.001,
                ))
                await asyncio.sleep(0.03)
                return CompletionResult(content="done")

        agent._llm = StreamingLLM()
        agent._LLM_PROGRESS_INTERVAL_S = 0.01
        agent._log = AsyncMock()

        result = await agent._complete_with_progress(
            state_name="branch",
            request_sequence=1,
            model="test",
            messages=[],
        )

        self.assertEqual(result.content, "done")
        messages = [call.args[0] for call in agent._log.await_args_list]
        self.assertTrue(any("is streaming from the provider" in item for item in messages))
        self.assertTrue(any("first chunk at 0.00s" in item for item in messages))

    def test_read_tools_can_inspect_external_paths_but_edits_stay_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "project"
            external = base / "toolchain"
            root.mkdir()
            external.mkdir()
            executable = external / "ninja.exe"
            executable.write_text("external marker\n", encoding="utf-8")
            manager = SourceManager(root)

            self.assertIn("external marker", manager.read_file(str(executable)))
            self.assertIn("ninja.exe", manager.list_files(str(external)))
            self.assertIn(
                str(executable).replace("\\", "/"),
                manager.search("external marker", str(external)),
            )
            with self.assertRaisesRegex(ValueError, "escapes project"):
                manager.apply_edit(str(executable), "external", "changed")

    def test_hypothesis_outcomes_are_preserved_for_next_strategy(self) -> None:
        agent = object.__new__(Agent)
        agent._hypothesis_history = []
        result = BranchResult(
            direction="target graph — Evidence: generated build metadata",
            success=False,
            time_s=12.5,
            description="candidate was slower than the verified reference",
            outcome="falsified",
        )

        Agent._record_hypothesis_outcome(agent, result)

        self.assertEqual(len(agent._hypothesis_history), 1)
        history = agent._hypothesis_history[0]
        self.assertIn("target graph", history)
        self.assertIn("falsified", history)
        self.assertIn("12.5000s", history)
        self.assertIn("candidate was slower", history)

    def test_integration_lessons_are_preserved_in_session(self) -> None:
        agent = object.__new__(Agent)
        agent._integration_lessons = []

        Agent._record_integration_lessons(
            agent,
            "FINAL_TIME: 9.5\n"
            "LESSONS: Combining the candidates duplicated header parsing; "
            "measure translation units before another PCH attempt.",
        )

        self.assertEqual(len(agent._integration_lessons), 1)
        self.assertIn(
            "measure translation units",
            agent._integration_lessons[0],
        )

    async def test_read_only_branch_is_rejected_without_running_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("original\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("read_only")
            executor = _NoRunExecutor()
            agent = object.__new__(Agent)
            agent._source_manager = manager
            agent._executor = executor
            agent._trunk = Conversation()
            agent._config = SimpleNamespace()
            agent._state = OptimizationState()
            agent._update_state = _noop
            agent._log = _noop

            async def read_only_tool_loop(*_args, **_kwargs):
                return (
                    "RESULT:\nstatus: falsified\n"
                    "description: generated target graph disproved the dependency"
                )

            agent._tool_loop = read_only_tool_loop

            result = await Agent._run_active_branch(agent, "inspect graph", 1)

            self.assertFalse(result.success)
            self.assertIsNone(result.time_s)
            self.assertIn("disproved the dependency", result.description)
            self.assertEqual(result.outcome, "falsified")
            self.assertEqual(executor.run_count, 0)
            manager.end_branch()

    async def test_unverified_branch_edits_are_rolled_back_without_auto_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("original\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("unverified")
            executor = _NoRunExecutor()
            agent = object.__new__(Agent)
            agent._source_manager = manager
            agent._executor = executor
            agent._trunk = Conversation()
            agent._config = SimpleNamespace()
            agent._state = OptimizationState()
            agent._update_state = _noop
            agent._log = _noop

            async def unverified_tool_loop(*_args, **_kwargs):
                self.assertEqual(
                    manager.apply_edit("main.py", "original", "candidate"), "OK"
                )
                return (
                    "RESULT:\nstatus: blocked\n"
                    "description: external debugger is unavailable"
                )

            agent._tool_loop = unverified_tool_loop

            result = await Agent._run_active_branch(
                agent, "try candidate", 1
            )

            self.assertFalse(result.success)
            self.assertIn("external debugger is unavailable", result.description)
            self.assertIn(
                "branch ended with unverified source changes",
                result.description,
            )
            self.assertEqual(result.outcome, "blocked")
            self.assertEqual(executor.run_count, 0)
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "original\n")

    async def test_diagnostic_instrumentation_is_recorded_without_candidate_run(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("original\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("diagnose")
            executor = _NoRunExecutor()
            agent = object.__new__(Agent)
            agent._source_manager = manager
            agent._executor = executor
            agent._trunk = Conversation()
            agent._config = SimpleNamespace()
            agent._state = OptimizationState()
            agent._update_state = _noop
            agent._log = AsyncMock()

            async def diagnostic_tool_loop(*_args, **_kwargs):
                self.assertEqual(
                    manager.apply_edit("main.py", "original", "instrumented"),
                    "OK",
                )
                return (
                    "RESULT:\nstatus: diagnosed\n"
                    "description: counters show the proposed stage is only 8% "
                    "of runtime"
                )

            agent._tool_loop = diagnostic_tool_loop

            result = await Agent._run_active_branch(
                agent, "Kind: diagnose | measure stage contribution", 1
            )

            self.assertFalse(result.success)
            self.assertEqual(result.outcome, "diagnosed")
            self.assertIn("only 8% of runtime", result.description)
            self.assertIn("transactionally rolled back", result.description)
            self.assertEqual(executor.run_count, 0)
            self.assertTrue(any(
                "Diagnostic completed:" in str(call.args[0])
                for call in agent._log.await_args_list
            ))
            manager.end_branch()
            self.assertEqual(source.read_text(encoding="utf-8"), "original\n")

    async def test_failed_candidate_keeps_model_and_harness_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("original\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("failed")
            executor = _NoRunExecutor()
            agent = object.__new__(Agent)
            agent._source_manager = manager
            agent._executor = executor
            agent._trunk = Conversation()
            agent._config = SimpleNamespace()
            agent._state = OptimizationState()
            agent._update_state = _noop
            agent._log = _noop

            async def failed_tool_loop(*_args, **_kwargs):
                self.assertEqual(
                    manager.apply_edit("main.py", "original", "candidate"),
                    "OK",
                )
                executor._run_target_called = True
                executor._last_run_valid = False
                executor._last_run_result = RunResult(
                    stdout="",
                    stderr="CUDA_ERROR_ILLEGAL_ADDRESS",
                    exit_code=4294967295,
                    wall_time_s=1.0,
                    failure_phase="timed",
                )
                return (
                    "RESULT:\nstatus: falsified\n"
                    "description: three equivalent control-flow forms crashed "
                    "at the same query"
                )

            agent._tool_loop = failed_tool_loop

            result = await Agent._run_active_branch(
                agent, "Kind: optimize | conditional query", 1
            )

            self.assertEqual(result.outcome, "falsified")
            self.assertIn("three equivalent control-flow forms", result.description)
            self.assertIn("phase=timed", result.description)
            self.assertIn("exit=4294967295", result.description)
            self.assertIn("CUDA_ERROR_ILLEGAL_ADDRESS", result.description)
            manager.end_branch()

    async def test_repair_branch_accepts_verified_fix_without_speedup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("broken\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("repair")
            executor = SimpleNamespace(
                _run_target_called=False,
                _last_run_valid=None,
                _last_run_result=None,
            )
            agent = object.__new__(Agent)
            agent._project_dir = root
            agent._session_goal = SessionGoal.REPAIR
            agent._source_manager = manager
            agent._candidate_store = CandidateStore(root)
            agent._executor = executor
            agent._trunk = Conversation()
            agent._config = SimpleNamespace()
            agent._candidate_sequence = 0
            agent._state = OptimizationState(baseline_time_s=1.0, best_time_s=1.0)
            agent._update_state = _noop
            agent._log = _noop

            async def repair_tool_loop(*_args, **_kwargs):
                self.assertEqual(
                    manager.apply_edit("main.py", "broken", "fixed"), "OK"
                )
                executor._run_target_called = True
                executor._last_run_valid = True
                executor._last_run_result = RunResult(
                    stdout="same semantic output",
                    stderr="",
                    exit_code=0,
                    wall_time_s=2.0,
                )
                return (
                    "RESULT:\nstatus: verified\ntime_s: 2.0\n"
                    "description: repaired shutdown ownership"
                )

            agent._tool_loop = repair_tool_loop

            result = await Agent._run_active_branch(
                agent, "repair shutdown ownership", 1
            )

            self.assertTrue(result.success)
            self.assertEqual(result.time_s, 2.0)
            self.assertIsNotNone(result.artifact)
            self.assertIn("correctness checks passed", result.description)
            manager.end_branch()

    async def test_strategize_keeps_tools_until_direction_is_ready(self) -> None:
        agent = object.__new__(Agent)
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._llm = _ScriptedLLM()
        agent._executor = _Executor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        response = await Agent._tool_loop(agent, Conversation(), "strategize")

        self.assertIsNotNone(response)
        assert response is not None
        self.assertIn("DIRECTIONS:", response)
        self.assertTrue(agent._llm.requests[0]["tools"])
        self.assertTrue(agent._llm.requests[1]["tools"])
        self.assertNotIn(
            "budget", str(agent._llm.requests[1]["messages"]).lower()
        )

    async def test_strategize_corrects_malformed_text_without_closing_tools(self) -> None:
        agent = object.__new__(Agent)
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._llm = _MalformedSynthesisLLM()
        agent._executor = _Executor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        response = await Agent._tool_loop(agent, Conversation(), "strategize")

        self.assertIsNotNone(response)
        assert response is not None
        self.assertIn("DIRECTIONS:", response)
        self.assertEqual(len(agent._llm.requests), 3)
        self.assertTrue(agent._llm.requests[1]["tools"])
        self.assertTrue(agent._llm.requests[2]["tools"])
        correction = agent._llm.requests[2]["messages"][-1]["content"]
        self.assertIn("did not contain a parseable", correction)

    async def test_branch_keeps_tools_available_until_result(self) -> None:
        agent = object.__new__(Agent)
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._llm = _BranchSummaryLLM()
        agent._executor = _Executor()
        agent._source_manager = SimpleNamespace(
            has_branch_changes=lambda: False,
        )
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        response = await Agent._tool_loop(agent, Conversation(), "branch")

        self.assertIsNotNone(response)
        assert response is not None
        self.assertIn("RESULT:", response)
        self.assertTrue(agent._llm.requests[0]["tools"])
        self.assertTrue(agent._llm.requests[1]["tools"])
        self.assertNotIn(
            "budget", str(agent._llm.requests[1]["messages"]).lower()
        )

    async def test_edited_branch_can_close_without_candidate_run(self) -> None:
        agent = object.__new__(Agent)
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._executor = _NoRunExecutor()
        agent._source_manager = SimpleNamespace(
            has_branch_changes=lambda: True,
        )
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        # Temporary profiler scripts count as branch edits. Requiring run_target
        # after an unavailable profiler would measure the unchanged program.
        for status in ("diagnosed", "blocked", "falsified"):
            with self.subTest(status=status):
                agent._llm = _DiagnosticSummaryLLM(status)
                response = await Agent._tool_loop(agent, Conversation(), "branch")
                self.assertIn(f"status: {status}", response or "")
                self.assertEqual(len(agent._llm.requests), 1)
        self.assertEqual(agent._executor.run_count, 0)

    async def test_invalid_measurement_gets_explicit_fix_instruction(self) -> None:
        agent = object.__new__(Agent)
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._llm = _InvalidRunLLM()
        agent._executor = _InvalidRunExecutor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        await Agent._tool_loop(agent, Conversation(), "branch")

        second_request = agent._llm.requests[1]["messages"]
        correction = "\n".join(
            message["content"]
            for message in second_request
            if message["role"] == "user"
        )
        self.assertIn("timing is invalid", correction)
        self.assertIn("Do not introduce a new optimization direction", correction)
        self.assertNotIn("retry budget", correction.lower())
        self.assertTrue(agent._llm.requests[1]["tools"])

    async def test_consolidation_requires_lessons_after_verification(self) -> None:
        agent = object.__new__(Agent)
        agent._optimization_mode = OptimizationMode.BUILD
        agent._llm_request_sequence = 0
        agent._state = OptimizationState()
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._llm = _MissingLessonsLLM()
        agent._executor = _ValidRunExecutor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None

        response = await Agent._tool_loop(agent, Conversation(), "consolidate")

        self.assertIsNotNone(response)
        assert response is not None
        self.assertIn("LESSONS:", response)
        self.assertEqual(len(agent._llm.requests), 3)
        messages = agent._llm.requests[2]["messages"]
        self.assertIn("omitted the required LESSONS", messages[-1]["content"])

    async def test_branch_guides_in_place_refinement_on_verified_regression_and_fast_submit_on_win(self) -> None:
        class _RefineAfterRegressionLLM:
            def __init__(self) -> None:
                self.requests: list[dict] = []

            async def complete(self, **kwargs):
                self.requests.append(kwargs)
                step = len(self.requests)
                if step == 1:
                    return CompletionResult(
                        content=None,
                        tool_calls=[{"id": "rt-1", "name": "run_target", "arguments": {}}],
                    )
                if step == 2:
                    return CompletionResult(
                        content=None,
                        tool_calls=[
                            {"id": "ed-1", "name": "edit_file", "arguments": {"path": "hot.cpp", "search": "a", "replace": "b"}},
                            {"id": "rt-2", "name": "run_target", "arguments": {}},
                        ],
                    )
                return CompletionResult(content="RESULT:\nstatus: verified\ndescription: refined in place")

        class _RefineExecutor:
            def __init__(self) -> None:
                self._run_target_called = False
                self._last_run_valid = None
                self._last_run_result = None
                self.run_count = 0

            async def execute(self, tool_call, **_kwargs):
                if tool_call.name == "run_target":
                    self.run_count += 1
                    self._run_target_called = True
                    self._last_run_valid = True
                    wall = 80.0 if self.run_count == 1 else 40.0
                    self._last_run_result = RunResult(stdout="ok", stderr="", exit_code=0, wall_time_s=wall)
                    return f'{{"verification_passed": true, "wall_time_s": {wall}}}'
                return "OK"

        agent = object.__new__(Agent)
        agent._optimization_mode = OptimizationMode.RUNTIME
        agent._session_goal = SessionGoal.OPTIMIZE
        agent._llm_request_sequence = 0
        agent._state = OptimizationState(baseline_time_s=60.0, best_time_s=60.0)
        agent._config = SimpleNamespace(model="test", temperature=0.0)
        agent._llm = _RefineAfterRegressionLLM()
        agent._executor = _RefineExecutor()
        agent._events = _Events()
        agent._update_state = _noop
        agent._log = _noop
        agent._log_tool_call = _noop
        agent._log_transcript = lambda *_args, **_kwargs: None
        agent._promote_candidate_direction = lambda: None

        response = await Agent._tool_loop(agent, Conversation(), "branch")

        self.assertIn("status: verified", response or "")
        after_regression = "\n".join(
            m["content"] for m in agent._llm.requests[1]["messages"] if m["role"] == "user"
        )
        self.assertIn("did NOT improve", after_regression)
        self.assertIn("Do NOT throw away your working edits", after_regression)
        after_win = "\n".join(
            m["content"] for m in agent._llm.requests[2]["messages"] if m["role"] == "user"
        )
        self.assertIn("improved the metric", after_win)
        self.assertIn("status: verified", after_win)
