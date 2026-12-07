from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from eleos.core.agent import Agent
from eleos.core.conversation import ToolCall
from eleos.core.user_input import UserInputMailbox
from eleos.engine.events import EventBus, EventKind
from eleos.engine.session import EngineConfig, EngineSession, PreflightEvidence
from eleos.engine.setup import SetupAssistant, SetupState
from eleos.llm import CachedLLMClient
from eleos.llm.client import CompletionResult, ProviderUnavailableError, is_transient_provider_error
from eleos.messages import AgentState
from eleos.projects import (
    CommandSpec,
    DiscoveryReport,
    ExecutionPlan,
    MeasurementPlan,
    OptimizationMode,
    SessionContract,
    ValidationPlan,
    ValidationStep,
)
from eleos.projects.inventory import ProjectInventory
from eleos.shell.runner import RunResult


class EventBusTests(unittest.IsolatedAsyncioTestCase):
    async def test_baseline_only_archive_resumes_at_strategy_without_rerunning_workload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = CommandSpec((sys.executable, "-c", "raise SystemExit(1)"))
            plan = ExecutionPlan(target="fixture", run=command, measurement_plan=MeasurementPlan((command,)))
            contract = SessionContract(plan=plan, mode=OptimizationMode.RUNTIME, objective="2x speedup")
            agent = Agent(
                target="fixture", project_dir=root, objective=contract.objective, model="worker-test",
                execution_plan=plan, session_contract=contract, benchmark_runs=1,
                initial_baseline=RunResult(stdout="stable", stderr="", exit_code=0, wall_time_s=2),
                initial_validation_count=1,
            )
            with patch.object(agent, "_run_strategy_cycle", new_callable=AsyncMock) as strategy:
                await agent.run(pause_after_baseline=True)
                strategy.assert_not_awaited()
            self.assertEqual(agent._artifacts.list_sessions(root)[0]["status"], "paused")
            restored = await EngineSession.from_archive(root, agent.session_id).prepare()
            self.assertEqual(restored._checker.baseline, "stable")
            with patch.object(restored, "_observe", new_callable=AsyncMock) as observe:
                with patch.object(restored, "_run_strategy_cycle", new_callable=AsyncMock) as strategy:
                    await restored._run_session()
                strategy.assert_awaited_once()
                observe.assert_not_awaited()

    async def test_engine_restores_explicit_agent_checkpoint_by_session_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print('ok')\n", encoding="utf-8")
            command = CommandSpec(
                (sys.executable, "main.py"),
                cwd="checkpoint-worktree",
                env=(("CHECKPOINT_ENV", "exact-value"),),
                timeout_s=41.0,
                label="run checkpoint fixture",
                stdin="checkpoint script\n",
            )
            plan = ExecutionPlan(
                target="main.py",
                run=command,
                measurement_plan=MeasurementPlan((command,)),
                build_inputs=("main.py",),
                metadata={"project_type": "checkpoint fixture"},
            )
            contract = SessionContract(
                plan=plan,
                mode=OptimizationMode.RUNTIME,
                objective="2x speedup",
            )
            original = Agent(
                target="main.py",
                objective="2x speedup",
                model="worker-test",
                observer_model="observer-test",
                reasoning_effort="max",
                observer_reasoning_effort="high",
                project_dir=root,
                session_contract=contract,
                execution_plan=plan,
            )
            original._checker.set_baseline("ok\n")
            original._state.state = AgentState.OPTIMIZING
            original._state.baseline_time_s = 4.0
            original._state.best_time_s = 3.0
            original._baseline_samples = [4.0]
            original._best_samples = [3.0]
            original._measurement_repeat = 3
            original._trial_timeout_s = 300.0
            original._executor.set_measurement_repeat(3)
            original._runtime.set_trial_timeout(300.0)
            original._trunk.add_system("checkpoint system")
            evidence_call = ToolCall(
                id="checkpoint-read",
                name="read_file",
                arguments={"path": "main.py"},
            )
            original._trunk.add_assistant("inspect current source", [evidence_call])
            original._trunk.add_tool_result(
                evidence_call.id,
                evidence_call.name,
                "print('ok')",
            )
            original._trunk.compact_with_tool_evidence(
                "preserved safe-boundary context",
                tool_names=frozenset({"read_file"}),
            )
            original._persist_first_chunk_timeout(405.0)
            original._save_checkpoint()
            session_id = original._artifacts.session_id
            original._artifacts.mark_running()
            original._artifacts.finish("cancelled")

            engine = EngineSession.from_archive(root, session_id)
            restored = await engine.prepare()
            self.assertEqual(restored._artifacts.session_id, session_id)
            self.assertEqual(restored._state.baseline_time_s, 4.0)
            self.assertEqual(restored._state.best_time_s, 3.0)
            self.assertEqual(restored._checker.baseline, "ok\n")
            self.assertEqual(restored._measurement_repeat, 3)
            self.assertEqual(engine.config.observer_model, "observer-test")
            self.assertEqual(engine.config.reasoning_effort, "max")
            self.assertEqual(engine.config.observer_reasoning_effort, "high")
            self.assertEqual(restored._config.reasoning_effort, "max")
            self.assertEqual(restored._observer.model, "observer-test")
            self.assertEqual(restored._observer.reasoning_effort, "high")
            self.assertEqual(restored._llm.first_chunk_timeout_s, 405.0)
            timeout_state = restored._artifacts.read_json(
                "llm-timeout-state.json"
            )
            self.assertEqual(timeout_state["next_first_chunk_timeout_s"], 405.0)
            restored_prompt = restored._trunk.messages[0].content or ""
            self.assertNotIn("checkpoint system", restored_prompt)
            self.assertIn('"cwd":"checkpoint-worktree"', restored_prompt)
            self.assertIn('"env":{"CHECKPOINT_ENV":"exact-value"}', restored_prompt)
            self.assertIn('"timeout_s":41.0', restored_prompt)
            self.assertIn('"stdin":"checkpoint script\\n"', restored_prompt)
            restored_context = restored._trunk.messages[1].content or ""
            self.assertIn("preserved safe-boundary context", restored_context)
            self.assertIn("print('ok')", restored_context)
            self.assertEqual(len(restored._trunk.retained_tool_evidence()), 1)

    async def test_fans_out_to_independent_subscribers(self) -> None:
        bus = EventBus()
        first = bus.subscribe()
        second = bus.subscribe()
        await bus.emit(EventKind.LOG, "hello")
        self.assertEqual((await first.get()).payload, "hello")
        self.assertEqual((await second.get()).payload, "hello")

    async def test_engine_preparation_does_not_block_event_loop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = EngineSession(EngineConfig(
                project_dir=Path(directory),
                target="virtual",
            ))
            self.assertIsNone(session.agent)
            self.assertFalse((Path(directory) / ".eleos").exists())

            class FakeAgent:
                async def run(self) -> None:
                    return None

            def slow_create():
                time.sleep(0.12)
                return FakeAgent()

            session._create_agent = slow_create
            ticks = 0
            prepare_task = asyncio.create_task(session.prepare())
            while not prepare_task.done():
                await asyncio.sleep(0.01)
                ticks += 1
            await prepare_task
            self.assertGreaterEqual(ticks, 5)
            self.assertIsNotNone(session.agent)

    async def test_engine_passes_confirmed_preflight_to_agent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            baseline = RunResult(
                stdout="verified", stderr="", exit_code=0, wall_time_s=42.0
            )
            evidence = PreflightEvidence(baseline, validation_count=3)
            config = EngineConfig(
                project_dir=Path(directory),
                target="virtual",
                preflight_evidence=evidence,
            )
            user_input = UserInputMailbox()
            session = EngineSession(config, user_input=user_input)

            with patch("eleos.core.agent.Agent") as agent_type:
                session._create_agent()

            kwargs = agent_type.call_args.kwargs
            self.assertIs(kwargs["initial_baseline"], baseline)
            self.assertEqual(kwargs["initial_validation_count"], 3)
            self.assertIs(kwargs["user_input"], user_input)


class AsyncSetupTests(unittest.IsolatedAsyncioTestCase):
    async def test_initial_context_survives_detector_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            context = "Deploy first, then time the existing benchmark wrapper."
            assistant = SetupAssistant(
                Path(directory), initial_context=(context,)
            )

            system = assistant.messages[0]["content"]
            contract_context = assistant._contract_context_messages()

            self.assertIn(context, system)
            self.assertIn(context, contract_context[0]["content"])
            self.assertIn("authoritative background", contract_context[0]["content"])

    async def test_detector_compaction_preserves_tool_result_failure_tail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assistant = SetupAssistant(Path(directory))
            assistant.messages.extend((
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "probe",
                        "type": "function",
                        "function": {
                            "name": "run_contract_command",
                            "arguments": "{}",
                        },
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": "probe",
                    "content": "result-head\n" + ("x" * 5_000) + "\nfailure-tail",
                },
            ))

            contract_context = assistant._contract_context_messages()

            self.assertIn("result-head", contract_context[1]["content"])
            self.assertIn("failure-tail", contract_context[1]["content"])

    async def test_setup_exposes_the_actual_execution_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assistant = SetupAssistant(Path(directory))
            system = assistant.messages[0]["content"]
            normalized_system = " ".join(system.split())
            self.assertIn(f"Harness process executable: {sys.executable}", system)
            self.assertIn("All submitted commands inherit this environment", system)
            self.assertIn("full host shell", system)
            self.assertIn(
                "run_shell",
                [tool["function"]["name"] for tool in assistant._tools],
            )
            self.assertIn(
                "run_contract_command",
                [tool["function"]["name"] for tool in assistant._tools],
            )
            self.assertIn("same argv, cwd, environment merge", system)
            self.assertIn("fresh_output_paths", system)
            self.assertIn("request counts do not close exploration", system)
            self.assertIn("batch independent searches", system.lower())
            self.assertIn("Treat repository evidence as provenance", system)
            self.assertIn("timed command through code", system)
            self.assertIn("must return exit code 0 on success", system)
            self.assertIn("external wall time of", system)
            self.assertIn("metric_command", system)
            self.assertIn("do not affect benchmark", system)
            self.assertIn(
                "acceptance workload around the user-visible operation",
                normalized_system,
            )
            self.assertIn(
                "Minimize unnecessary",
                normalized_system,
            )
            self.assertIn(
                "reuse existing state when requested",
                normalized_system,
            )
            self.assertIn(
                "Synthetic perturbations and reduced probes are useful diagnostic evidence",
                normalized_system,
            )
            self.assertIn(
                "scope conclusions to what they measured",
                normalized_system,
            )

    async def test_inventory_runs_off_event_loop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            progress = []
            assistant = SetupAssistant(
                Path(directory), progress_callback=progress.append
            )

            def slow_inventory() -> str:
                time.sleep(0.12)
                return "slow inventory"

            assistant.inventory.inventory = slow_inventory
            ticks = 0
            inventory_task = asyncio.create_task(assistant._ensure_inventory())
            while not inventory_task.done():
                await asyncio.sleep(0.01)
                ticks += 1
            await inventory_task
            self.assertGreaterEqual(ticks, 5)
            self.assertIn("slow inventory", assistant.messages[-1]["content"])
            self.assertEqual(
                [item.kind for item in progress],
                ["inventory_start", "inventory_complete"],
            )

    async def test_setup_runs_proposal_preflight_without_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print('ok')\n", encoding="utf-8")
            assistant = SetupAssistant(
                root,
                constraints=("do not add dependencies",),
            )
            assistant._preflight_detector = AsyncMock()
            command = {
                "argv": [sys.executable, "main.py"],
                "label": "run main",
            }
            detector = {
                "target": "main.py",
                "project_type": "Python command-line program",
                "mode": "runtime",
                "workload": None,
                "objective": "2x speedup",
                "modifiable_roots": ["."],
                "constraints": ["preserve CLI output"],
                "build_inputs": ["main.py"],
                "artifacts": [],
                "validation_steps": [],
                "measurement": {
                    "description": "main.py runtime",
                    "reset_paths": [],
                    "prepare_commands": [],
                    "timed_commands": [command],
                    "output_command": None,
                    "suggested_repeats": 3,
                    "evidence": ["main.py is the requested executable target"],
                },
                "rationale": "Measure the requested program directly.",
            }
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector-1",
                    "name": "submit_session_detector",
                    "arguments": detector,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nOptimize main.py runtime."),
            ])

            proposal = await assistant.respond("optimize main.py")
            self.assertIsNone(proposal.config)
            self.assertIn("SESSION_PROPOSAL", proposal.text)
            self.assertIn('"argv":', proposal.text)
            self.assertIn('"cwd": "."', proposal.text)
            self.assertIn('"env": {}', proposal.text)
            self.assertIn('"timeout_s": 300.0', proposal.text)
            self.assertIn("Preserved between samples", proposal.text)
            self.assertIn(
                "Session scope: this session performs only the optimize objective. "
                "Repair and optimization are separate sessions.",
                proposal.text,
            )
            self.assertNotIn("Optimize main.py runtime.", proposal.text)

            llm_calls_before_preflight = assistant.client.complete.await_count
            self.assertEqual(llm_calls_before_preflight, 1)
            preflight = await assistant.run_preflight()
            self.assertIsNotNone(preflight.config)
            assert preflight.config is not None
            self.assertEqual(preflight.config.optimization_mode, OptimizationMode.RUNTIME)
            self.assertEqual(
                preflight.config.constraints,
                ("do not add dependencies", "preserve CLI output"),
            )
            setup_messages = preflight.config.setup_transcript
            self.assertEqual(setup_messages[1]["role"], "assistant")
            self.assertIn(
                "What would you like to optimize or repair?",
                setup_messages[1]["content"],
            )
            self.assertIn("optimize main.py", str(setup_messages))
            self.assertIn(
                "Each session does one of optimization or repair, not both.",
                setup_messages[1]["content"],
            )
            self.assertEqual(assistant._state, SetupState.READY)
            self.assertEqual(
                assistant.client.complete.await_count,
                llm_calls_before_preflight,
            )

    async def test_mode_hint_cannot_override_llm_inferred_contract_category(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print('ok')\n", encoding="utf-8")
            assistant = SetupAssistant(
                root,
                optimization_mode=OptimizationMode.RUNTIME,
            )
            assistant._preflight_detector = AsyncMock()
            command = {
                "argv": [sys.executable, "main.py"],
                "label": "measure build workflow",
            }
            contract = {
                "target": "incremental build",
                "project_type": "free-form build workflow",
                "mode": "build",
                "goal": "optimize",
                "workload": "rebuild one changed input",
                "objective": "2x speedup",
                "modifiable_roots": ["."],
                "constraints": [],
                "build_inputs": ["main.py"],
                "artifacts": [],
                "validation_steps": [],
                "measurement": {
                    "description": "incremental build wall time",
                    "reset_paths": [],
                    "prepare_commands": [],
                    "timed_commands": [command],
                    "output_command": None,
                    "suggested_repeats": 1,
                    "evidence": ["the measured command performs the requested build"],
                },
                "rationale": "The executable workflow is a build measurement.",
            }
            assistant.client.complete = AsyncMock(return_value=CompletionResult(
                content=None,
                tool_calls=[{
                    "id": "contract-1",
                    "name": "submit_session_contract",
                    "arguments": contract,
                }],
            ))

            proposal = await assistant.respond("optimize the incremental build")
            self.assertIsNone(proposal.config)
            preflight = await assistant.run_preflight()

            self.assertIsNotNone(preflight.config)
            assert preflight.config is not None
            self.assertEqual(
                preflight.config.optimization_mode,
                OptimizationMode.BUILD,
            )
            assert preflight.config.session_contract is not None
            self.assertEqual(
                preflight.config.session_contract.mode,
                OptimizationMode.BUILD,
            )
            self.assertIn(
                "Suggested display category: runtime",
                assistant.messages[0]["content"],
            )

    async def test_config_keeps_reusable_preflight_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print('ok')\n", encoding="utf-8")
            assistant = SetupAssistant(root)
            command = {
                "argv": [sys.executable, "main.py"],
                "label": "run main",
            }
            detector = {
                "target": "main.py",
                "project_type": "free-form target",
                "mode": "runtime",
                "workload": None,
                "objective": "2x speedup",
                "modifiable_roots": ["."],
                "constraints": [],
                "build_inputs": ["main.py"],
                "artifacts": [],
                "validation_steps": [],
                "measurement": {
                    "description": "target runtime",
                    "reset_paths": [],
                    "prepare_commands": [],
                    "timed_commands": [command],
                    "output_command": None,
                    "suggested_repeats": 1,
                    "evidence": ["explicit user workflow"],
                },
                "rationale": "Use the explicitly supplied workflow.",
            }
            baseline = RunResult(
                stdout="ok\n", stderr="", exit_code=0, wall_time_s=12.0
            )
            evidence = PreflightEvidence(baseline, validation_count=0)
            assistant._preflight_detector = AsyncMock(return_value=evidence)
            assistant.client.complete = AsyncMock(side_effect=[
                CompletionResult(content=None, tool_calls=[{
                    "id": "detector",
                    "name": "submit_session_detector",
                    "arguments": detector,
                }]),
                CompletionResult(content="SESSION_PROPOSAL\nUse the exact workflow."),
            ])

            await assistant.respond("optimize the supplied workflow")
            preflight = await assistant.run_preflight()

            assert preflight.config is not None
            self.assertIs(preflight.config.preflight_evidence, evidence)

    def test_discovery_prompt_keeps_contract_comment_and_evidence(self) -> None:
        command = CommandSpec(argv=("benchmark",), label="benchmark")
        plan = ExecutionPlan(
            target="target",
            run=command,
            measurement_plan=MeasurementPlan(
                timed_commands=(command,),
                evidence=("wrapper isolates the requested stage",),
            ),
            metadata={"contract_comment": "The user confirmed this boundary."},
        )
        report = DiscoveryReport(
            project_root=Path("/project"),
            plan=plan,
            inventory=(),
            repository={},
        )

        prompt = report.to_prompt()

        self.assertIn("wrapper isolates the requested stage", prompt)
        self.assertIn("The user confirmed this boundary.", prompt)

    def test_discovery_prompt_keeps_exact_command_runtime_fields(self) -> None:
        command = CommandSpec(
            argv=("interpreter", "--quiet"),
            cwd="external/worktree",
            env=(("TOOLCHAIN", "custom-location"),),
            timeout_s=47.5,
            label="prepare exact environment",
            stdin="initialize toolchain\nbuild target\n",
        )
        plan = ExecutionPlan(
            target="target",
            run=command,
            measurement_plan=MeasurementPlan(
                timed_commands=(command,),
                prepare_commands=(command,),
                observation_commands=(command,),
                metric_command=command,
                output_command=command,
            ),
            validation_plan=ValidationPlan(steps=(ValidationStep(command=command),)),
        )
        report = DiscoveryReport(
            project_root=Path("/project"),
            plan=plan,
            inventory=(),
            repository={},
        )

        prompt = report.to_prompt()

        self.assertIn('"argv":["interpreter","--quiet"]', prompt)
        self.assertIn('"cwd":"external/worktree"', prompt)
        self.assertIn('"env":{"TOOLCHAIN":"custom-location"}', prompt)
        self.assertIn('"timeout_s":47.5', prompt)
        self.assertIn('"label":"prepare exact environment"', prompt)
        self.assertIn('"stdin":"initialize toolchain\\nbuild target\\n"', prompt)

    def test_strategy_prompt_keeps_provenance_without_repeating_runtime_plans(self) -> None:
        command = CommandSpec(
            argv=("expensive-runner", "--exact-workload"),
            cwd="external/worktree",
        )
        plan = ExecutionPlan(
            target="target",
            run=command,
            measurement_plan=MeasurementPlan(
                timed_commands=(command,),
                evidence=("the timed command exercises the requested boundary",),
            ),
            validation_plan=ValidationPlan(
                steps=(ValidationStep(command=command),)
            ),
            build_inputs=("src/entry.cpp",),
            artifacts=("build/output.bin",),
            metadata={"contract_comment": "Keep the user-defined workload intact."},
        )
        report = DiscoveryReport(
            project_root=Path("/project"),
            plan=plan,
            inventory=("src/entry.cpp", "src/detail.cpp"),
            repository={"branch": "main"},
        )

        prompt = report.to_strategy_prompt()

        self.assertIn("src/entry.cpp", prompt)
        self.assertIn("build/output.bin", prompt)
        self.assertIn("the timed command exercises the requested boundary", prompt)
        self.assertIn("Keep the user-defined workload intact.", prompt)
        self.assertIn('"branch":"main"', prompt)
        self.assertNotIn("expensive-runner", prompt)
        self.assertNotIn("Generic inventory", prompt)


class ProjectInventoryTests(unittest.TestCase):
    def test_initial_inventory_is_bounded_and_keeps_shallow_files_visible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.txt").write_text("root\n", encoding="utf-8")
            (root / "src").mkdir()
            (root / "src" / "main.cpp").write_text("int main() {}\n", encoding="utf-8")
            noise = root / "aaa-artifacts" / "nested"
            noise.mkdir(parents=True)
            for index in range(450):
                (noise / f"artifact-{index:04d}.bin").write_bytes(b"x")

            inventory = ProjectInventory(root).inventory()

            self.assertLessEqual(len(inventory), 33_000)
            self.assertIn("manifest.txt", inventory)
            self.assertIn("src/main.cpp", inventory)
            self.assertIn("truncated by its context budget", inventory)

    def test_inventory_prunes_internal_state_and_avoids_symlink_recursion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".git" / "objects").mkdir(parents=True)
            (root / ".git" / "objects" / "hidden").write_text(
                "ignored", encoding="utf-8"
            )
            (root / "src").mkdir()
            (root / "src" / "main.cpp").write_text("main", encoding="utf-8")
            try:
                (root / "src" / "loop").symlink_to(
                    root / "src", target_is_directory=True
                )
            except OSError as error:
                self.skipTest(f"symlinks unavailable: {error}")

            paths = ProjectInventory(root).paths()

            self.assertIn("src/main.cpp", paths)
            self.assertIn("src/loop", paths)
            self.assertFalse(any(path.startswith(".git/") for path in paths))


class LLMCacheTests(unittest.IsolatedAsyncioTestCase):
    def test_rate_limit_is_retryable_until_provider_reports_exhausted_quota(self) -> None:
        class RateLimitError(Exception):
            status_code = 429

        self.assertTrue(is_transient_provider_error(RateLimitError("too many requests")))
        self.assertFalse(is_transient_provider_error(RateLimitError("insufficient_quota")))

    async def test_disabled_cache_always_calls_provider_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="done", tool_calls=None)
                )],
                usage=None,
            )
            provider = AsyncMock(return_value=response)
            client = CachedLLMClient(Path(directory), enabled=False)
            request = {
                "model": "test",
                "messages": [{"role": "user", "content": "same"}],
            }
            with patch("eleos.llm.client._provider_completion", provider):
                first = await client.complete(**request)
                second = await client.complete(**request)

            self.assertFalse(first.cache_hit)
            self.assertFalse(second.cache_hit)
            self.assertEqual(provider.await_count, 2)
            self.assertEqual(client.cache.stats.hits, 0)
            self.assertEqual(client.cache.stats.misses, 2)
            self.assertFalse((Path(directory) / ".eleos" / "cache").exists())

    async def test_explicit_empty_tools_are_forwarded_to_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
                usage=None,
            )
            provider = AsyncMock(return_value=response)
            client = CachedLLMClient(Path(directory))
            with patch("eleos.llm.client._provider_completion", provider):
                await client.complete(
                    model="test",
                    messages=[{"role": "user", "content": "synthesize"}],
                    tools=[],
                )
            self.assertEqual(provider.await_args.kwargs["tools"], [])
            self.assertEqual(provider.await_args.kwargs["timeout"], 180.0)
            self.assertTrue(provider.await_args.kwargs["stream"])
            self.assertEqual(
                provider.await_args.kwargs["stream_options"],
                {"include_usage": True},
            )

    async def test_streaming_aggregates_text_tool_calls_and_usage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            async def response_stream():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(
                        content="hel",
                        tool_calls=[SimpleNamespace(
                            index=0,
                            id="call-",
                            function=SimpleNamespace(
                                name="read_", arguments='{"pa'
                            ),
                        )],
                    ))],
                    usage=None,
                )
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(
                        content="lo",
                        tool_calls=[SimpleNamespace(
                            index=0,
                            id="1",
                            function=SimpleNamespace(
                                name="file", arguments='th":"x"}'
                            ),
                        )],
                    ))],
                    usage=None,
                )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=4,
                        completion_tokens=3,
                        total_tokens=7,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=2),
                    ),
                )

            provider = AsyncMock(return_value=response_stream())
            client = CachedLLMClient(Path(directory))
            with patch("eleos.llm.client._provider_completion", provider):
                result = await client.complete(
                    model="test", messages=[{"role": "user", "content": "x"}]
                )

            self.assertEqual(result.content, "hello")
            self.assertEqual(result.tool_calls, [{
                "id": "call-1",
                "name": "read_file",
                "arguments": '{"path":"x"}',
            }])
            self.assertEqual(result.usage["total_tokens"], 7)
            self.assertEqual(result.usage["cached_prompt_tokens"], 2)

    async def test_active_stream_can_outlive_idle_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            async def response_stream():
                for content in ("still", " ", "working"):
                    await asyncio.sleep(0.02)
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(
                            content=content, tool_calls=None
                        ))],
                        usage=None,
                    )

            provider = AsyncMock(return_value=response_stream())
            request_progress = []
            stream_progress = []
            client = CachedLLMClient(
                Path(directory),
                request_timeout_s=0.1,
                total_timeout_s=0.5,
                request_callback=request_progress.append,
                stream_callback=stream_progress.append,
            )
            with patch("eleos.llm.client._provider_completion", provider):
                result = await client.complete(
                    model="test", messages=[{"role": "user", "content": "x"}]
                )

            self.assertEqual(result.content, "still working")
            self.assertEqual(
                [progress.stage for progress in request_progress],
                ["post_started", "post_completed"],
            )
            self.assertTrue(request_progress[1].streaming)
            self.assertEqual(
                [progress.chunk_count for progress in stream_progress],
                [1, 2, 3],
            )
            self.assertTrue(all(progress.attempt == 1 for progress in stream_progress))
            self.assertGreaterEqual(
                stream_progress[0].elapsed_s,
                stream_progress[0].post_elapsed_s,
            )
            self.assertGreater(stream_progress[0].stream_elapsed_s, 0)

    async def test_first_chunk_timeout_grows_for_the_next_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider_timeouts = []
            persisted_timeouts = []

            async def provider(**kwargs):
                provider_timeouts.append(kwargs["timeout"])
                if kwargs["timeout"] == 0.01:
                    await asyncio.sleep(10)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(
                        content="ready", tool_calls=None
                    ))],
                    usage=None,
                )

            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_INITIAL_S": "0.001",
                "ELEOS_LLM_RECONNECT_MAX_S": "0.001",
            }):
                client = CachedLLMClient(
                    Path(directory),
                    request_timeout_s=0.01,
                    total_timeout_s=0.2,
                    first_chunk_timeout_callback=persisted_timeouts.append,
                )
            with patch("eleos.llm.client._provider_completion", provider):
                result = await client.complete(
                    model="test", messages=[{"role": "user", "content": "x"}]
                )

            self.assertEqual(result.content, "ready")
            self.assertEqual(provider_timeouts, [0.01, 0.015])
            self.assertEqual(persisted_timeouts, [0.015])
            self.assertEqual(client.first_chunk_timeout_s, 0.015)

    async def test_post_timeout_is_distinct_from_first_stream_chunk_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            async def slow_post(**_kwargs):
                await asyncio.sleep(10)

            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_ATTEMPTS": "1",
            }):
                post_client = CachedLLMClient(
                    Path(directory) / "post",
                    request_timeout_s=0.01,
                    total_timeout_s=0.2,
                )
            with patch("eleos.llm.client._provider_completion", slow_post):
                with self.assertRaises(ProviderUnavailableError) as post_error:
                    await post_client.complete(
                        model="test", messages=[{"role": "user", "content": "x"}]
                    )
            self.assertIn("POST did not return", str(post_error.exception))

            async def open_silent_stream(**_kwargs):
                async def response_stream():
                    await asyncio.sleep(10)
                    yield None
                return response_stream()

            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_ATTEMPTS": "1",
            }):
                stream_client = CachedLLMClient(
                    Path(directory) / "stream",
                    request_timeout_s=0.01,
                    total_timeout_s=0.2,
                )
            with patch("eleos.llm.client._provider_completion", open_silent_stream):
                with self.assertRaises(ProviderUnavailableError) as stream_error:
                    await stream_client.complete(
                        model="test", messages=[{"role": "user", "content": "x"}]
                    )
            self.assertIn("no first chunk", str(stream_error.exception))

    async def test_idle_partial_stream_is_discarded_before_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            calls = 0

            async def provider(**_kwargs):
                nonlocal calls
                calls += 1

                async def response_stream():
                    if calls == 1:
                        yield SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(
                                content="discarded", tool_calls=None
                            ))],
                            usage=None,
                        )
                        await asyncio.sleep(10)
                    else:
                        yield SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(
                                content="complete", tool_calls=None
                            ))],
                            usage=None,
                        )

                return response_stream()

            reconnects = []
            adaptive_timeouts = []
            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_INITIAL_S": "0.001",
                "ELEOS_LLM_RECONNECT_MAX_S": "0.001",
            }):
                client = CachedLLMClient(
                    Path(directory),
                    request_timeout_s=0.01,
                    total_timeout_s=0.2,
                    reconnect_callback=reconnects.append,
                    first_chunk_timeout_callback=adaptive_timeouts.append,
                )
            request = {
                "model": "test", "messages": [{"role": "user", "content": "x"}]
            }
            with patch("eleos.llm.client._provider_completion", provider):
                result = await client.complete(**request)
                cached = await client.complete(**request)

            self.assertEqual(result.content, "complete")
            self.assertEqual(cached.content, "complete")
            self.assertTrue(cached.cache_hit)
            self.assertEqual(calls, 2)
            self.assertEqual(len(reconnects), 1)
            self.assertEqual(adaptive_timeouts, [])
            self.assertEqual(client.first_chunk_timeout_s, 0.01)

    async def test_total_stream_timeout_remains_finite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            async def provider(**_kwargs):
                async def response_stream():
                    while True:
                        await asyncio.sleep(0)
                        yield SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(
                                content="x", tool_calls=None
                            ))],
                            usage=None,
                        )

                return response_stream()

            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_ATTEMPTS": "2",
                "ELEOS_LLM_RECONNECT_INITIAL_S": "0.001",
                "ELEOS_LLM_RECONNECT_MAX_S": "0.001",
            }):
                client = CachedLLMClient(
                    Path(directory),
                    request_timeout_s=0.5,
                    total_timeout_s=0.03,
                )
            with patch("eleos.llm.client._provider_completion", provider):
                with self.assertRaises(ProviderUnavailableError) as raised:
                    await client.complete(
                        model="test",
                        messages=[{"role": "user", "content": "x"}],
                    )

            self.assertEqual(raised.exception.attempts, 2)
            self.assertIn("total timeout", str(raised.exception.provider_error))

    async def test_reasoning_effort_is_forwarded_and_separates_cache_entries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="done", tool_calls=None)
                )],
                usage=None,
            )
            provider = AsyncMock(return_value=response)
            client = CachedLLMClient(Path(directory))
            request = {
                "model": "openai/gpt-5.6-sol",
                "messages": [{"role": "user", "content": "reason"}],
            }
            with patch("eleos.llm.client._provider_completion", provider):
                first = await client.complete(**request, reasoning_effort="max")
                repeated = await client.complete(**request, reasoning_effort="max")
                changed = await client.complete(**request, reasoning_effort="high")

            self.assertFalse(first.cache_hit)
            self.assertTrue(repeated.cache_hit)
            self.assertFalse(changed.cache_hit)
            self.assertEqual(provider.await_count, 2)
            self.assertEqual(
                [call.kwargs["reasoning_effort"] for call in provider.await_args_list],
                ["max", "high"],
            )

    async def test_each_provider_timeout_participates_in_retry_burst(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider_timeouts = []

            async def never_finishes(**kwargs):
                provider_timeouts.append(kwargs["timeout"])
                await asyncio.sleep(10)

            reconnects = []
            persisted_timeouts = []
            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_ATTEMPTS": "3",
                "ELEOS_LLM_RECONNECT_INITIAL_S": "0.001",
                "ELEOS_LLM_RECONNECT_MAX_S": "0.001",
            }):
                client = CachedLLMClient(
                    Path(directory),
                    request_timeout_s=0.01,
                    reconnect_callback=reconnects.append,
                    first_chunk_timeout_callback=persisted_timeouts.append,
                )
            with patch("eleos.llm.client._provider_completion", never_finishes):
                with self.assertRaises(ProviderUnavailableError):
                    await asyncio.wait_for(client.complete(
                        model="test", messages=[{"role": "user", "content": "x"}]
                    ), timeout=1)
            self.assertEqual(len(reconnects), 2)
            self.assertEqual(provider_timeouts, [0.01, 0.015, 0.0225])
            self.assertEqual(persisted_timeouts, [0.015, 0.0225, 0.03375])

    async def test_transient_disconnect_retries_the_exact_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="reconnected", tool_calls=None)
                )],
                usage=None,
            )
            async def interrupted_stream():
                delta = SimpleNamespace(content="partial response", tool_calls=None)
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
                raise ConnectionError("connection reset")

            interrupted = [interrupted_stream() for _ in range(4)]
            provider = AsyncMock(side_effect=[*interrupted, response])
            reconnects = []
            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_INITIAL_S": "0.001",
                "ELEOS_LLM_RECONNECT_MAX_S": "0.004",
            }):
                os.environ.pop("ELEOS_LLM_RECONNECT_ATTEMPTS", None)
                client = CachedLLMClient(
                    Path(directory), reconnect_callback=reconnects.append
                )
            with patch("eleos.llm.client._provider_completion", provider):
                result = await client.complete(
                    model="test", messages=[{"role": "user", "content": "x"}]
                )
            self.assertEqual(result.content, "reconnected")
            self.assertEqual(provider.await_args_list, [provider.await_args] * 5)
            self.assertEqual([r.delay_s for r in reconnects], [0.001, 0.002, 0.004, 0.004])

    async def test_stop_during_provider_backoff_cancels_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reconnecting = asyncio.Event()
            client = CachedLLMClient(
                Path(directory), reconnect_callback=lambda _: reconnecting.set()
            )
            provider = AsyncMock(side_effect=ConnectionError("offline"))
            with patch("eleos.llm.client._provider_completion", provider):
                request = asyncio.create_task(client.complete(
                    model="test", messages=[{"role": "user", "content": "x"}]
                ))
                await asyncio.wait_for(reconnecting.wait(), timeout=2)
                request.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await request
            provider.assert_awaited_once()

    async def test_transient_retry_burst_stops_with_resumable_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider = AsyncMock(side_effect=ConnectionError("offline"))
            with patch.dict(os.environ, {
                "ELEOS_LLM_RECONNECT_ATTEMPTS": "3",
                "ELEOS_LLM_RECONNECT_INITIAL_S": "0.001",
                "ELEOS_LLM_RECONNECT_MAX_S": "0.001",
            }):
                client = CachedLLMClient(Path(directory))
            with patch("eleos.llm.client._provider_completion", provider):
                with self.assertRaises(ProviderUnavailableError) as raised:
                    await client.complete(
                        model="test", messages=[{"role": "user", "content": "x"}]
                    )
            self.assertEqual(raised.exception.attempts, 3)
            self.assertEqual(provider.await_count, 3)

    async def test_cross_process_identical_requests_share_one_provider_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            counter = root / "provider-calls"
            script = (
                "import asyncio, sys\n"
                "from pathlib import Path\n"
                "from types import SimpleNamespace\n"
                "import eleos.llm.client as module\n"
                "from eleos.llm import CachedLLMClient\n"
                "async def provider(**kwargs):\n"
                "    with Path(sys.argv[2]).open('a', encoding='utf-8') as handle:\n"
                "        handle.write('call\\n')\n"
                "    await asyncio.sleep(0.15)\n"
                "    message = SimpleNamespace(content='shared', tool_calls=None)\n"
                "    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)\n"
                "async def main():\n"
                "    module._provider_completion = provider\n"
                "    result = await CachedLLMClient(Path(sys.argv[1])).complete(\n"
                "        model='test', messages=[{'role': 'user', 'content': 'same'}])\n"
                "    print(result.content, result.cache_hit)\n"
                "asyncio.run(main())\n"
            )
            command = (sys.executable, "-c", script, str(root), str(counter))
            processes = [
                await asyncio.create_subprocess_exec(
                    *command,
                    cwd=str(Path(__file__).resolve().parents[1]),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                for _ in range(2)
            ]
            outputs = await asyncio.wait_for(
                asyncio.gather(*(process.communicate() for process in processes)),
                timeout=5,
            )

            for process, (stdout, stderr) in zip(processes, outputs):
                self.assertEqual(process.returncode, 0, (stdout + stderr).decode())
            self.assertEqual(counter.read_text(encoding="utf-8"), "call\n")
            self.assertEqual(
                sorted(stdout.decode().strip() for stdout, _stderr in outputs),
                ["shared False", "shared True"],
            )

    async def test_concurrent_identical_requests_share_one_provider_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="shared", tool_calls=None)
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=2, completion_tokens=1, total_tokens=3
                ),
            )

            async def delayed_response(**_kwargs):
                await asyncio.sleep(0.05)
                return response

            provider = AsyncMock(side_effect=delayed_response)
            first_client = CachedLLMClient(Path(directory))
            second_client = CachedLLMClient(Path(directory))
            request = {
                "model": "test",
                "messages": [{"role": "user", "content": "same"}],
            }
            with patch("eleos.llm.client._provider_completion", provider):
                results = await asyncio.gather(
                    first_client.complete(**request),
                    second_client.complete(**request),
                )

            self.assertEqual(provider.await_count, 1)
            self.assertEqual([result.content for result in results], ["shared", "shared"])
            self.assertEqual(
                sorted(result.cache_hit for result in results), [False, True]
            )

    async def test_identical_completion_calls_provider_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
                usage=SimpleNamespace(
                    prompt_tokens=2,
                    completion_tokens=1,
                    total_tokens=3,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=1),
                ),
            )
            provider = AsyncMock(return_value=response)
            client = CachedLLMClient(Path(directory))
            with patch("eleos.llm.client._provider_completion", provider):
                first = await client.complete(model="test", messages=[{"role": "user", "content": "x"}])
                second = await client.complete(model="test", messages=[{"role": "user", "content": "x"}])
            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)
            self.assertEqual(provider.await_count, 1)
            self.assertEqual(first.usage["cached_prompt_tokens"], 1)
            self.assertEqual(second.usage, first.usage)
            self.assertTrue(provider.await_args.kwargs["stream"])
            self.assertEqual(
                provider.await_args.kwargs["extra_body"], {"stream": True}
            )

    async def test_request_behavior_and_provider_route_are_part_of_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
                usage=None,
            )
            provider = AsyncMock(return_value=response)
            client = CachedLLMClient(Path(directory))
            messages = [{"role": "user", "content": "x"}]
            with patch("eleos.llm.client._provider_completion", provider):
                first = await client.complete(
                    model="test", messages=messages, drop_params=True
                )
                changed_behavior = await client.complete(
                    model="test", messages=messages, drop_params=False
                )
                repeated = await client.complete(
                    model="test", messages=messages, drop_params=False
                )
                with patch.dict(os.environ, {
                    "OPENAI_API_BASE": "https://provider.example/v1",
                    "OPENAI_API_VERSION": "future-version",
                    "OPENAI_API_KEY": "must-not-be-persisted",
                }):
                    changed_route = await client.complete(
                        model="test", messages=messages, drop_params=False
                    )

            self.assertFalse(first.cache_hit)
            self.assertFalse(changed_behavior.cache_hit)
            self.assertTrue(repeated.cache_hit)
            self.assertFalse(changed_route.cache_hit)
            self.assertEqual(provider.await_count, 3)
            cache_text = "".join(
                path.read_text(encoding="utf-8")
                for path in (Path(directory) / ".eleos" / "cache").rglob("*.json")
            )
            self.assertNotIn("must-not-be-persisted", cache_text)

    async def test_openai_prompt_cache_uses_stable_explicit_breakpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
                usage=None,
            )
            provider = AsyncMock(return_value=response)
            client = CachedLLMClient(Path(directory))
            messages = [
                {
                    "role": "system",
                    "content": "stable agent instructions",
                    "cache_control": {"type": "ephemeral"},
                },
                {"role": "user", "content": "first dynamic context"},
            ]
            followup_messages = [
                messages[0],
                {"role": "user", "content": "different dynamic context"},
            ]
            with patch("eleos.llm.client._provider_completion", provider):
                await client.complete(model="openai/gpt-6.2-sol", messages=messages)
                await client.complete(
                    model="openai/gpt-6.2-sol", messages=followup_messages
                )

            first_request = provider.await_args_list[0].kwargs
            second_request = provider.await_args_list[1].kwargs
            expected_prefix = [{
                "type": "text",
                "text": "stable agent instructions",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }]
            self.assertEqual(first_request["messages"][0]["content"], expected_prefix)
            self.assertEqual(
                first_request["prompt_cache_options"], {"mode": "implicit"}
            )
            self.assertEqual(
                first_request["prompt_cache_key"], second_request["prompt_cache_key"]
            )
            self.assertEqual(
                messages[0]["cache_control"], {"type": "ephemeral"}
            )

    async def test_non_openai_route_keeps_provider_neutral_cache_markers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
                usage=None,
            )
            provider = AsyncMock(return_value=response)
            client = CachedLLMClient(Path(directory))
            messages = [{
                "role": "system",
                "content": "stable instructions",
                "cache_control": {"type": "ephemeral"},
            }]
            with patch("eleos.llm.client._provider_completion", provider):
                await client.complete(model="anthropic/claude", messages=messages)

            self.assertEqual(provider.await_args.kwargs["messages"], messages)
            self.assertNotIn("prompt_cache_key", provider.await_args.kwargs)
            self.assertNotIn("prompt_cache_options", provider.await_args.kwargs)

    async def test_openai_route_retries_once_without_unsupported_breakpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class UnsupportedBreakpointError(Exception):
                status_code = 400

            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
                usage=None,
            )
            provider = AsyncMock(side_effect=[
                UnsupportedBreakpointError(
                    "该模型不支持 prompt_cache_breakpoint 参数"
                ),
                response,
                response,
            ])
            client = CachedLLMClient(Path(directory))
            messages = [{
                "role": "system",
                "content": "stable agent instructions",
                "cache_control": {"type": "ephemeral"},
            }, {"role": "user", "content": "first dynamic context"}]

            with patch("eleos.llm.client._provider_completion", provider):
                result = await client.complete(
                    model="openai/gpt-6.2-sol", messages=messages
                )
                await client.complete(
                    model="openai/gpt-6.2-sol",
                    messages=[messages[0], {
                        "role": "user", "content": "second dynamic context"
                    }],
                )

            self.assertEqual(result.content, "done")
            self.assertEqual(provider.await_count, 3)
            first_request, fallback_request, later_request = (
                call.kwargs for call in provider.await_args_list
            )
            self.assertIn(
                "prompt_cache_breakpoint",
                str(first_request["messages"][0]["content"]),
            )
            self.assertEqual(
                fallback_request["messages"][0]["content"],
                "stable agent instructions",
            )
            self.assertNotIn("prompt_cache_options", fallback_request)
            self.assertTrue(fallback_request["prompt_cache_key"])
            self.assertNotIn(
                "prompt_cache_breakpoint",
                str(later_request["messages"][0]["content"]),
            )
            self.assertNotIn("prompt_cache_options", later_request)

    async def test_openai_route_falls_back_on_generic_bad_request_breakpoint_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class GenericBadRequestError(Exception):
                status_code = 400

            response = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
                usage=None,
            )
            provider = AsyncMock(side_effect=[
                GenericBadRequestError("OpenAIException - Upstream request failed"),
                response,
            ])
            client = CachedLLMClient(Path(directory))
            messages = [{
                "role": "system",
                "content": "stable agent instructions",
                "cache_control": {"type": "ephemeral"},
            }, {"role": "user", "content": "first dynamic context"}]

            with patch("eleos.llm.client._provider_completion", provider):
                result = await client.complete(
                    model="openai/gpt-6.2-sol", messages=messages
                )

            self.assertEqual(result.content, "ok")
            self.assertEqual(provider.await_count, 2)
            self.assertFalse(client._openai_explicit_cache_breakpoints)
            fallback_request = provider.await_args_list[1].kwargs
            self.assertEqual(
                fallback_request["messages"][0]["content"],
                "stable agent instructions",
            )
            self.assertNotIn("prompt_cache_options", fallback_request)
            self.assertTrue(fallback_request["prompt_cache_key"])


if __name__ == "__main__":
    unittest.main()
