from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from eleos.core.agent import Agent
from eleos.core.conversation import Conversation
from eleos.core.source_manager import SourceManager
from eleos.core.user_input import UserInputMailbox
from eleos.llm import (
    CompletionResult,
    ProviderRequestProgress,
    ProviderStreamProgress,
    ProviderUnavailableError,
)
from eleos.messages import OptimizationState
from eleos.projects import (
    CommandSpec,
    ExecutionPlan,
    MeasurementPlan,
    OptimizationMode,
    SessionContract,
    SessionGoal,
)
from eleos.shell.runner import RunResult


class _Executor:
    async def execute(self, _tool_call, **_kwargs):
        return "tool output"


class _Events:
    async def emit(self, *_args, **_kwargs):
        return None


async def _noop(*_args, **_kwargs):
    return None


def _minimal_loop_agent(llm, executor=None) -> Agent:
    agent = object.__new__(Agent)
    agent._llm = llm
    agent._LLM_PROGRESS_INTERVAL_S = 10
    agent._user_input = UserInputMailbox()
    agent._direction_reject_event = asyncio.Event()
    agent._active_direction = None
    agent._direction_rejection_reason = ""
    agent._session_finish_event = asyncio.Event()
    agent._session_finish_reason = ""
    agent._trunk = Conversation()
    agent._optimization_mode = OptimizationMode.BUILD
    agent._session_goal = SessionGoal.OPTIMIZE
    agent._repair_completed = False
    agent._performance_objective = None
    agent._objective = "make it faster"
    agent._hypothesis_history = []
    agent._flexible_accepted_ledger = []
    agent._flexible_rejected_ledger = []
    agent._flexible_unaccepted_since_commit = 0
    agent._llm_request_sequence = 0
    agent._state = OptimizationState()
    agent._config = SimpleNamespace(model="test", temperature=0.0)
    agent._executor = executor or _Executor()
    agent._events = _Events()
    agent._update_state = _noop
    agent._log = _noop
    agent._log_tool_call = _noop
    agent._log_transcript = lambda *_args, **_kwargs: None
    return agent


class AgentToolLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_failure_pauses_until_user_context_retries(self) -> None:
        class RecoveringLLM:
            def __init__(self) -> None:
                self.requests: list[dict] = []

            async def complete(self, **kwargs):
                self.requests.append(kwargs)
                if len(self.requests) == 1:
                    raise ProviderUnavailableError(3, ConnectionError("offline"))
                return CompletionResult(content="Finished after reconnect.")

        agent = _minimal_loop_agent(RecoveringLLM())
        conversation = Conversation()
        task = asyncio.create_task(Agent._tool_loop(agent, conversation, "agent"))
        while not getattr(agent, "_provider_waiting", False) and not task.done():
            await asyncio.sleep(0)
        self.assertFalse(task.done())
        Agent.add_user_context(agent, "the endpoint is back; preserve this fact")
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("Finished", response or "")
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
                return CompletionResult(content="Recovered cleanly.")

        agent = _minimal_loop_agent(RecoveringLLM())
        task = asyncio.create_task(Agent._tool_loop(agent, Conversation(), "agent"))
        while not getattr(agent, "_provider_waiting", False) and not task.done():
            await asyncio.sleep(0)
        self.assertFalse(task.done())
        Agent.add_user_context(agent, "the API is available again")
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("Recovered", response or "")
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
                return CompletionResult(content="Used supplied ownership fact.")

        agent = _minimal_loop_agent(ContextAwareLLM())
        conversation = Conversation()
        task = asyncio.create_task(Agent._tool_loop(agent, conversation, "agent"))
        await agent._llm.started.wait()
        Agent.add_user_context(agent, "the plug-in binary is built separately")
        await asyncio.sleep(0)

        self.assertFalse(task.done())
        self.assertFalse(agent._llm.cancelled.is_set())
        agent._llm.release.set()
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("ownership", response or "")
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
                return CompletionResult(content="Done with queued context.")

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

        agent = _minimal_loop_agent(ToolThenAnswerLLM(), executor=BlockingExecutor())
        conversation = Conversation()
        task = asyncio.create_task(Agent._tool_loop(agent, conversation, "agent"))
        await agent._executor.started.wait()
        Agent.add_user_context(agent, "the generated library owns this symbol")
        await asyncio.sleep(0)

        self.assertFalse(task.done())
        self.assertFalse(agent._executor.cancelled)
        agent._executor.release.set()
        response = await asyncio.wait_for(task, timeout=1)

        self.assertIn("Done", response or "")
        self.assertFalse(agent._executor.cancelled)
        self.assertIn(
            "the generated library owns this symbol",
            str(agent._llm.requests[1]["messages"]),
        )

    async def test_user_reject_reverts_uncommitted_edits_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("original\n", encoding="utf-8")
            cmd = CommandSpec((sys.executable, "-c", "print('ok')"))
            plan = ExecutionPlan(target="main.py", run=cmd, measurement_plan=MeasurementPlan((cmd,)))
            contract = SessionContract(plan=plan, mode=OptimizationMode.RUNTIME, objective="2x speedup")
            agent = Agent(
                target="main.py",
                project_dir=root,
                session_contract=contract,
                benchmark_runs=1,
                initial_baseline=RunResult("ok", "", 0, 10.0),
            )
            started = asyncio.Event()
            calls = 0

            async def fake_complete(*_args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return CompletionResult(content=None, tool_calls=[
                        {"id": "e1", "name": "edit_file", "arguments": {"path": "main.py", "search": "original", "replace": "candidate"}},
                        {"id": "s1", "name": "run_shell", "arguments": {"command": "echo wait"}},
                    ])
                self.assertIn("User rejected", str(kwargs["messages"]))
                return CompletionResult(content="Stopped cleanly after pivot.")

            orig_execute = agent._executor.execute

            async def slow_shell(tc, **kwargs):
                if tc.name == "run_shell":
                    started.set()
                    await asyncio.sleep(10)
                return await orig_execute(tc, **kwargs)

            agent._executor.execute = slow_shell
            agent._complete_with_progress = fake_complete
            task = asyncio.create_task(agent.run())
            await started.wait()

            rejected = agent.reject_current_direction("wrong binary")
            await asyncio.wait_for(task, timeout=5)

            self.assertEqual(rejected, "checkpoint-v0")
            self.assertEqual(source.read_text(encoding="utf-8"), "original\n")
            self.assertFalse(agent._source_manager.branch_active)

    async def test_user_finish_cancels_and_rolls_back_uncommitted_edits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("original\n", encoding="utf-8")
            cmd = CommandSpec((sys.executable, "-c", "print('ok')"))
            plan = ExecutionPlan(target="main.py", run=cmd, measurement_plan=MeasurementPlan((cmd,)))
            contract = SessionContract(plan=plan, mode=OptimizationMode.RUNTIME, objective="2x speedup")
            agent = Agent(
                target="main.py",
                project_dir=root,
                session_contract=contract,
                benchmark_runs=1,
                initial_baseline=RunResult("ok", "", 0, 10.0),
            )
            started = asyncio.Event()

            async def fake_complete(*_args, **_kwargs):
                return CompletionResult(content=None, tool_calls=[
                    {"id": "e1", "name": "edit_file", "arguments": {"path": "main.py", "search": "original", "replace": "candidate"}},
                    {"id": "s1", "name": "run_shell", "arguments": {"command": "echo wait"}},
                ])

            orig_execute = agent._executor.execute

            async def slow_shell(tc, **kwargs):
                if tc.name == "run_shell":
                    started.set()
                    await asyncio.sleep(10)
                return await orig_execute(tc, **kwargs)

            agent._executor.execute = slow_shell
            agent._complete_with_progress = fake_complete
            task = asyncio.create_task(agent.run())
            await started.wait()

            active = agent.request_finish("enough evidence")
            await asyncio.wait_for(task, timeout=5)

            self.assertEqual(active, "checkpoint-v0")
            self.assertEqual(source.read_text(encoding="utf-8"), "original\n")
            self.assertFalse(agent._source_manager.branch_active)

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
            state_name="agent",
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
            state_name="agent",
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
            state_name="agent",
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

    async def test_repair_session_accepts_verified_fix_without_speedup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = root / "app.py"
            app.write_text("FIXED = False\n", encoding="utf-8")
            cmd = CommandSpec((sys.executable, "-c", "print('stable')"))
            plan = ExecutionPlan(target="app.py", run=cmd, measurement_plan=MeasurementPlan((cmd,)))
            contract = SessionContract(
                plan=plan,
                mode=OptimizationMode.RUNTIME,
                goal=SessionGoal.REPAIR,
                objective="repair failing target",
            )
            agent = Agent(
                target="app.py",
                project_dir=root,
                session_contract=contract,
                benchmark_runs=1,
                initial_baseline=RunResult("stable", "boom", 1, 0.2),
            )

            async def fake_measure(repeat: int = 1) -> RunResult:
                if "FIXED = True" in app.read_text(encoding="utf-8"):
                    return RunResult("stable", "", 0, 1.5)  # slower than failing baseline, still valid repair!
                return RunResult("stable", "boom", 1, 0.2)

            agent._runtime.run = fake_measure
            agent._complete_with_progress = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[
                    {"id": "e1", "name": "edit_file", "arguments": {"path": "app.py", "search": "FIXED = False", "replace": "FIXED = True"}},
                    {"id": "r1", "name": "run_target", "arguments": {}},
                ]),
            ])
            await agent.run()

            self.assertTrue(agent._repair_completed)
            self.assertEqual(agent._state.accepted_changes, 1)
            self.assertEqual(app.read_text(encoding="utf-8"), "FIXED = True\n")


if __name__ == "__main__":
    unittest.main()
