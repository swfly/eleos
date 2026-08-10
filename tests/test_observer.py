from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from eleos.app import EleosApp
from eleos.core.agent import Agent, BranchResult
from eleos.core.observer import Observer
from eleos.core.session_artifacts import SessionArtifacts
from eleos.core.transcript import TranscriptRecorder
from eleos.engine.events import EngineEvent, EventBus, EventKind
from eleos.llm.client import CompletionResult
from eleos.messages import LogMessage
from eleos.ui.dialog import DialogSubmit, ObserverSubmit
from textual.widgets import RichLog


class ObserverEvidenceTests(unittest.IsolatedAsyncioTestCase):
    def _observer(self, root: Path) -> tuple[Observer, TranscriptRecorder, EventBus]:
        artifacts = SessionArtifacts(root, {"title": "observer fixture"})
        transcript = TranscriptRecorder(artifacts)
        events = EventBus()
        observer = Observer(
            project_dir=root,
            model="observer-test",
            events=events,
            transcript=transcript,
            cache_enabled=False,
        )
        return observer, transcript, events

    async def test_unmatched_query_lets_observer_judge_recent_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            observer, transcript, events = self._observer(Path(directory))
            transcript.record("log", {
                "ts": 1.0,
                "role": "system",
                "text": "baseline completed normally",
            })
            observer._llm.complete = AsyncMock(return_value=CompletionResult(
                content=(
                    "The current logs do not contain evidence of a database "
                    "migration failure."
                ),
            ))
            queue = events.subscribe()

            answer = await observer.answer("where is the database migration failure?")

            self.assertIn("do not contain evidence", answer)
            observer._llm.complete.assert_awaited_once()
            supplied = observer._llm.complete.await_args.kwargs["messages"][1]["content"]
            self.assertIn("baseline completed normally", supplied)
            event = await queue.get()
            self.assertEqual(event.kind, EventKind.LOG)
            self.assertEqual(event.payload.role, "observer")

    async def test_empty_transcript_still_calls_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            observer, _transcript, _events = self._observer(Path(directory))
            observer._llm.complete = AsyncMock(return_value=CompletionResult(
                content="Nothing has been recorded yet.",
            ))

            answer = await observer.answer("what happened?")

            self.assertEqual(answer, "Nothing has been recorded yet.")
            observer._llm.complete.assert_awaited_once()
            supplied = observer._llm.complete.await_args.kwargs["messages"][1]["content"]
            self.assertIn("(none recorded yet)", supplied)

    async def test_chinese_status_query_receives_recent_english_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            observer, transcript, _events = self._observer(Path(directory))
            transcript.record("log", {
                "ts": 1.0,
                "role": "system",
                "text": "Baseline preflight passed in 18.4 seconds.",
            })
            observer._llm.complete = AsyncMock(return_value=CompletionResult(
                content="基线预检已经通过，记录耗时为 18.4 秒。",
            ))

            answer = await observer.answer("有基线测试结果了吗")

            self.assertIn("已经通过", answer)
            supplied = observer._llm.complete.await_args.kwargs["messages"][1]["content"]
            self.assertIn("Baseline preflight passed", supplied)

    async def test_short_followup_receives_recent_observer_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            observer, transcript, _events = self._observer(Path(directory))
            transcript.record("observer_request", {
                "ts": 1.0,
                "request_kind": "query",
                "question": "基线通过了吗？",
            })
            transcript.record("observer_response", {
                "ts": 2.0,
                "request_kind": "query",
                "text": "基线尚未通过，当前构建仍在链接阶段失败。",
            })
            transcript.record("log", {
                "ts": 3.0,
                "role": "system",
                "text": "Worker started another strategy request.",
            })
            observer._llm.complete = AsyncMock(return_value=CompletionResult(
                content="意思是基线命令还没有成功结束。",
            ))

            await observer.answer("啥意思？")

            supplied = observer._llm.complete.await_args.kwargs["messages"][1]["content"]
            self.assertIn("基线通过了吗", supplied)
            self.assertIn("仍在链接阶段失败", supplied)

    async def test_query_sends_focused_and_recent_log_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            observer, transcript, _events = self._observer(Path(directory))
            transcript.record("log", {
                "ts": 1.0,
                "role": "system",
                "text": "unrelated baseline message",
            })
            transcript.record("tool_interaction", {
                "ts": 2.0,
                "name": "run_shell",
                "arguments": {"command": "build"},
                "result": "link failed: unresolved external symbol device_shutdown",
            })
            observer._llm.complete = AsyncMock(return_value=CompletionResult(
                content="The recorded build failed during linking.",
            ))

            answer = await observer.answer("why did the link fail?")

            self.assertIn("failed during linking", answer)
            messages = observer._llm.complete.await_args.kwargs["messages"]
            supplied = messages[1]["content"]
            self.assertIn("unresolved external symbol", supplied)
            self.assertIn("Focused matching evidence", supplied)
            self.assertIn("Recent session evidence", supplied)
            self.assertIn("unrelated baseline message", supplied)
            self.assertEqual(observer._llm.complete.await_args.kwargs["tools"], [])

    async def test_query_receives_complete_direction_summary_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            observer, transcript, _events = self._observer(Path(directory))
            for sequence in range(1, 26):
                transcript.record("branch_outcome", {
                    "ts": float(sequence),
                    "sequence": sequence,
                    "status": "rejected",
                    "summary": f"attempt summary {sequence}",
                })
            observer._llm.complete = AsyncMock(return_value=CompletionResult(
                content="There are 25 recorded attempts.",
            ))

            await observer.answer("解读一下目前为止所有的 attempt")

            supplied = observer._llm.complete.await_args.kwargs["messages"][1]["content"]
            self.assertIn("Complete direction summary index", supplied)
            self.assertIn("#1 [rejected]: attempt summary 1", supplied)
            self.assertIn("#25 [rejected]: attempt summary 25", supplied)

    async def test_direction_summary_uses_an_isolated_bounded_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            observer, _transcript, events = self._observer(Path(directory))
            observer._llm.complete = AsyncMock(return_value=CompletionResult(
                content=(
                    "SUMMARY: Tried CUDA unity with generated sources excluded; "
                    "the clean build passed and improved 12%, so retain this mechanism."
                ),
            ))
            queue = events.subscribe()

            summary = await observer.summarize_direction(
                direction="Enable bounded CUDA unity compilation",
                outcome="accepted",
                description="Clean build passed with a 12% improvement.",
                time_s=88.0,
            )

            self.assertIsNotNone(summary)
            self.assertFalse(summary.startswith("SUMMARY:"))
            messages = observer._llm.complete.await_args.kwargs["messages"]
            self.assertEqual(len(messages), 2)
            self.assertIn("Enable bounded CUDA unity", messages[1]["content"])
            self.assertNotIn("Recent session evidence", messages[1]["content"])
            event = await queue.get()
            self.assertEqual(event.payload.role, "observer")
            self.assertTrue(event.payload.text.startswith("Direction summary:"))


class ObserverLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_branch_observer_nodes_run_outside_source_transaction(self) -> None:
        agent = object.__new__(Agent)
        transaction = MagicMock()
        transaction.in_branch = False
        transaction.branch_provenance.return_value = None
        transaction.begin_branch.side_effect = lambda _name: setattr(
            transaction, "in_branch", True
        )
        transaction.end_branch.side_effect = lambda: setattr(
            transaction, "in_branch", False
        )
        agent._source_manager = transaction
        agent._artifacts = None
        agent._ensure_control_state = MagicMock()
        agent._log = AsyncMock()
        agent._active_direction = None
        agent._direction_rejection_reason = ""
        agent._direction_reject_event = asyncio.Event()
        nodes: list[str] = []

        async def explain(node: str, _summary: str) -> None:
            self.assertFalse(transaction.in_branch)
            nodes.append(node)

        agent._observer = MagicMock()
        agent._observer.explain = explain
        agent._run_active_branch = AsyncMock(return_value=BranchResult(
            direction="inspect shutdown ordering",
            success=False,
            description="not reproduced",
            outcome="falsified",
        ))

        await Agent._run_branch(agent, "inspect shutdown ordering", 4)

        self.assertEqual(nodes, ["branch_enter", "branch_leave"])
        self.assertFalse(transaction.in_branch)

    async def test_observer_failure_is_nonfatal_to_worker(self) -> None:
        agent = object.__new__(Agent)
        agent._observer = MagicMock()
        agent._observer.explain = AsyncMock(side_effect=RuntimeError("offline"))
        agent._log = AsyncMock()

        await Agent._observe_lifecycle(agent, "strategy_result", "selected x")

        agent._log.assert_awaited_once()


class ObserverTUIRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_app_routes_worker_and_observer_to_separate_dialogs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class UIOnlyApp(EleosApp):
                def on_mount(self) -> None:
                    pass

            app = UIOnlyApp(Path(directory))
            async with app.run_test(size=(140, 30)) as pilot:
                app._event_queue = asyncio.Queue()
                consumer = asyncio.create_task(app._consume_events())
                try:
                    await app._event_queue.put(EngineEvent(
                        EventKind.LOG,
                        LogMessage("worker evidence", role="agent"),
                    ))
                    await app._event_queue.put(EngineEvent(
                        EventKind.LOG,
                        LogMessage("observer explanation", role="observer"),
                    ))
                    await pilot.pause()

                    agent_log = app.query_one("#dialog-log", RichLog)
                    observer_log = app.query_one("#observer-log", RichLog)
                    agent_text = "\n".join(
                        agent_log.render_line(line).text
                        for line in range(agent_log.size.height)
                    )
                    observer_text = "\n".join(
                        observer_log.render_line(line).text
                        for line in range(observer_log.size.height)
                    )
                    self.assertIn("worker evidence", agent_text)
                    self.assertNotIn("observer explanation", agent_text)
                    self.assertIn("observer explanation", observer_text)
                    self.assertNotIn("worker evidence", observer_text)
                finally:
                    consumer.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await consumer

    async def test_observer_dialog_input_does_not_enter_worker_mailbox(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class UIOnlyApp(EleosApp):
                def on_mount(self) -> None:
                    pass

            app = UIOnlyApp(Path(directory))
            answered = asyncio.Event()

            class FakeEngine:
                async def ask_observer(self, question: str) -> str:
                    self.question = question
                    answered.set()
                    return "answer"

            async with app.run_test(size=(140, 30)):
                engine = FakeEngine()
                app._engine = engine
                app.on_observer_submit(ObserverSubmit("what happened?"))
                await asyncio.wait_for(answered.wait(), timeout=1)

                self.assertFalse(app._user_input.has_pending())
                self.assertEqual(engine.question, "what happened?")

    async def test_ask_does_not_enter_worker_mailbox(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = EleosApp(Path(directory))
            answered = asyncio.Event()

            class FakeEngine:
                async def ask_observer(self, question: str) -> str:
                    self.question = question
                    answered.set()
                    return "answer"

            engine = FakeEngine()
            app._engine = engine

            app.on_dialog_submit(DialogSubmit("/ask what happened?"))
            await asyncio.wait_for(answered.wait(), timeout=1)

            self.assertFalse(app._user_input.has_pending())
            self.assertEqual(engine.question, "what happened?")


if __name__ == "__main__":
    unittest.main()
