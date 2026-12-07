"""Evidence-driven optimization and repair agent.

Implements a continuous single-loop engineering workflow (OBSERVE -> ITERATE)
backed by transactional source editing, mechanical benchmark/correctness
verification, automatic checkpoint commits, safe rollback, and a trailing
mechanical session ledger.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eleos.core.branch_progress import BranchProgress
from eleos.core.benchmark import (
    BenchmarkComparison,
    BenchmarkGate,
    capture_benchmark_environment,
)
from eleos.core.constraints import normalize_constraints
from eleos.core.conversation import Conversation, RUNTIME_CONTEXT_PREFIX, ToolCall
from eleos.core.hypotheses import HypothesisLibrary, HypothesisRecord
from eleos.core.objective import parse_objective
from eleos.core.observer import Observer
from eleos.core.prompts import build_kickoff_message, build_system_prompt
from eleos.core.session_artifacts import SessionArtifacts, redact_sensitive_text
from eleos.core.source_manager import SourceManager
from eleos.core.tools import ToolExecutor, get_tools_for_state
from eleos.core.transcript import TranscriptRecorder
from eleos.core.user_input import UserInputMailbox
from eleos.engine.events import EventBus, EventKind
from eleos.llm import (
    CachedLLMClient,
    ProviderReconnect,
    ProviderRequestProgress,
    ProviderStreamProgress,
)
from eleos.messages import (
    AcceptedChangeRecord,
    AgentState,
    LogMessage,
    OptimizationState,
    StateUpdate,
)
from eleos.projects import (
    ExecutionPlan,
    OptimizationMode,
    PlanOverrides,
    ProjectInventory,
    ProjectRuntime,
    SessionContract,
    SessionGoal,
)
from eleos.shell.runner import RunResult
from eleos.verifier.checker import Checker

_LLM_TIMEOUT_STATE_ARTIFACT = "llm-timeout-state.json"


@dataclass(frozen=True)
class CandidateMeasurement:
    """Fresh reference and candidate evidence for one acceptance decision."""

    comparison: BenchmarkComparison
    reference_result: RunResult
    candidate_result: RunResult
    observations: tuple[dict, ...]


class _DirectionRejected(Exception):
    """Internal control-flow signal for a user-rejected active attempt."""


class _SessionFinishRequested(Exception):
    """Internal control-flow signal for a user-requested graceful finish."""


@dataclass
class AgentConfig:
    """Configuration for the optimization agent."""

    model: str = "gpt-4o-mini"
    reasoning_effort: str | None = None
    temperature: float = 0.3
    benchmark_runs: int = 0
    minimum_improvement: float = 0.0
    trial_timeout_s: float = 0.0


class Agent:
    """Autonomous optimization and repair agent with mechanical verification."""

    _LLM_PROGRESS_INTERVAL_S = 15.0

    def __init__(
        self,
        target: str,
        workload: str | None = None,
        objective: str = "2x speedup",
        model: str = "gpt-4o-mini",
        reasoning_effort: str | None = None,
        project_dir: Path | None = None,
        events: EventBus | None = None,
        cache_enabled: bool = True,
        plan_overrides: PlanOverrides | None = None,
        benchmark_runs: int = 0,
        minimum_improvement: float = 0.0,
        trial_timeout_s: float = 0.0,
        optimization_mode: OptimizationMode = OptimizationMode.RUNTIME,
        constraints: tuple[str, ...] = (),
        setup_transcript: tuple[dict, ...] = (),
        session_contract: SessionContract | None = None,
        execution_plan: ExecutionPlan | None = None,
        initial_baseline: RunResult | None = None,
        initial_validation_count: int = 0,
        session_artifacts: SessionArtifacts | None = None,
        resume_checkpoint: dict | None = None,
        user_input: UserInputMailbox | None = None,
        observer_model: str | None = None,
        observer_reasoning_effort: str | None = None,
    ) -> None:
        self._project_dir = (project_dir or Path.cwd()).resolve()
        self._config = AgentConfig(
            model=model,
            reasoning_effort=reasoning_effort,
            benchmark_runs=benchmark_runs,
            minimum_improvement=minimum_improvement,
            trial_timeout_s=trial_timeout_s,
        )
        if benchmark_runs < 0:
            raise ValueError("benchmark_runs must be non-negative")
        if trial_timeout_s < 0:
            raise ValueError("trial_timeout_s must be non-negative")
        self._benchmark_gate = BenchmarkGate(minimum_improvement)
        self._baseline_samples: list[float] = []
        self._best_samples: list[float] = []
        self._benchmark_observations: list[dict] = []
        self._measurement_context = ""
        self._measurement_repeat = 1
        self._trial_timeout_s = 0.0
        self._hypothesis_history: list[str] = []
        self._flexible_accepted_ledger: list[dict[str, Any]] = []
        self._flexible_rejected_ledger: list[dict[str, Any]] = []
        self._flexible_unaccepted_since_commit: int = 0
        self._hypothesis_sequence = 0
        self._blocked_reason: str | None = None
        self._profile_diagnostic: str | None = None
        self._measurement_failure_description: str | None = None
        self._repair_baseline_diagnostic = "(not available)"
        self._initial_baseline = initial_baseline
        self._initial_validation_count = initial_validation_count

        if session_contract is not None:
            target = session_contract.plan.target
            workload = session_contract.workload
            objective = session_contract.objective
            optimization_mode = session_contract.mode
            constraints = session_contract.constraints
            execution_plan = session_contract.plan
        self._session_contract = session_contract
        self._session_goal = (
            session_contract.goal
            if session_contract is not None else SessionGoal.OPTIMIZE
        )
        self._repair_completed = False

        # Contract-derived target info
        self._target = target  # relative path
        self._workload = workload
        self._objective = objective
        self._optimization_mode = optimization_mode
        self._constraints = normalize_constraints(constraints)
        self._performance_objective = (
            parse_objective(objective)
            if self._session_goal is SessionGoal.OPTIMIZE else None
        )

        # Generic harness services
        self._checker = Checker()
        self._source_manager = SourceManager(
            self._project_dir,
            modifiable_roots=(
                session_contract.modifiable_roots
                if session_contract is not None else (".",)
            ),
        )
        self._hypothesis_library = HypothesisLibrary(self._project_dir)

        if execution_plan is None:
            raise ValueError("Agent requires an init-confirmed SessionContract")
        self._discovery = ProjectInventory(self._project_dir).describe(execution_plan)
        self._runtime = ProjectRuntime(
            self._discovery,
            optimization_mode=self._optimization_mode,
        )
        self._runtime.cache.enabled = cache_enabled
        self._events = events or EventBus()
        self._artifacts = session_artifacts or SessionArtifacts(self._project_dir, {
            "title": (
                session_contract.title
                if session_contract is not None and session_contract.title
                else self._objective
            ),
            "target": self._target,
            "workload": self._workload,
            "objective": self._objective,
            "model": self._config.model,
            "reasoning_effort": self._config.reasoning_effort,
            "observer_model": observer_model or self._config.model,
            "observer_reasoning_effort": (
                observer_reasoning_effort
                if observer_reasoning_effort is not None
                else self._config.reasoning_effort
            ),
            "project_type": self._discovery.plan.metadata.get(
                "project_type", "unspecified"
            ),
            "optimization_mode": self._optimization_mode.value,
            "session_goal": self._session_goal.value,
            "constraints": list(self._constraints),
        })
        self._source_manager.configure_transaction_journal(
            self._artifacts.session_dir
        )
        recovered_transaction_files = (
            self._source_manager.recover_interrupted_transaction()
            if self._artifacts.is_resumed else []
        )
        restored_first_chunk_timeout_s = self._restored_first_chunk_timeout()
        self._llm = CachedLLMClient(
            self._project_dir,
            enabled=cache_enabled,
            reconnect_callback=self._provider_reconnect,
            first_chunk_timeout_s=restored_first_chunk_timeout_s,
            first_chunk_timeout_callback=self._persist_first_chunk_timeout,
            request_callback=self._provider_request_progress,
            stream_callback=self._provider_stream_progress,
        )

        # Tool executor
        self._executor = ToolExecutor(
            source_manager=self._source_manager,
            runtime=self._runtime,
            checker=self._checker,
            hypothesis_library=self._hypothesis_library,
            session_artifacts=self._artifacts,
            record_measurement=self._record_target_measurement,
        )

        # Trunk conversation
        self._trunk = Conversation()

        # State
        self._state = OptimizationState(target=target, objective=objective)
        self._llm_request_sequence = 0
        self._user_input = user_input or UserInputMailbox()
        self._direction_reject_event = asyncio.Event()
        self._active_direction: str | None = None
        self._direction_rejection_reason = ""
        self._session_finish_event = asyncio.Event()
        self._session_finish_reason = ""
        self._provider_resume_event = asyncio.Event()
        self._provider_waiting = False
        self._provider_request_stage = "idle"
        self._provider_request_attempt = 0
        self._provider_post_elapsed_s: float | None = None
        self._provider_stream_attempt = 0
        self._provider_stream_chunks = 0
        self._provider_first_chunk_elapsed_s: float | None = None

        # One authoritative transcript covers setup, agent events, and tool use.
        self._transcript = TranscriptRecorder(self._artifacts)
        self._transcript_path = self._transcript.path
        self._observer = Observer(
            project_dir=self._project_dir,
            model=observer_model or self._config.model,
            reasoning_effort=(
                observer_reasoning_effort
                if observer_reasoning_effort is not None
                else self._config.reasoning_effort
            ),
            events=self._events,
            transcript=self._transcript,
            cache_enabled=cache_enabled,
        )
        if recovered_transaction_files:
            self._log_transcript("transaction_recovery", {
                "actor": "harness",
                "restored_files": recovered_transaction_files,
            })
        if setup_transcript:
            self._log_transcript("setup", {"messages": list(setup_transcript)})
        self._benchmark_observations_path = self._artifacts.ensure_stream(
            "benchmark-observations.jsonl"
        )
        self._resume_ready = False
        if resume_checkpoint is not None:
            self._restore_checkpoint(resume_checkpoint)

    # --- Helpers ---

    async def _log(self, text: str, role: str = "system") -> None:
        await self._events.emit(EventKind.LOG, LogMessage(text=text, role=role))
        self._log_transcript("log", {"actor": "harness", "role": role, "text": text})

    def _provider_reconnect(self, notice: ProviderReconnect) -> None:
        """Persist and display provider reconnects without ending Agent work."""
        detail = redact_sensitive_text(notice.error)[:1000]
        if hasattr(self, "_transcript"):
            self._log_transcript("provider_reconnect", {
                "actor": "harness",
                "attempt": notice.attempt,
                "delay_s": notice.delay_s,
                "error": detail,
                "next_first_chunk_timeout_s": notice.first_chunk_timeout_s,
            })
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        deadline = (
            f" Next initial response deadline: {notice.first_chunk_timeout_s:g}s."
            if notice.first_chunk_timeout_s is not None else ""
        )
        loop.create_task(self._events.emit(
            EventKind.LOG,
            LogMessage(
                f"Provider disconnected; reconnecting in {notice.delay_s:.1f}s "
                f"({detail}).{deadline}",
                role="error",
            ),
        ))

    def _provider_request_progress(self, progress: ProviderRequestProgress) -> None:
        """Track whether an attempt is blocked in POST or in its response stream."""
        self._provider_request_attempt = progress.attempt
        self._provider_request_stage = progress.stage
        if progress.stage == "post_started":
            self._provider_post_elapsed_s = None
            self._provider_stream_attempt = progress.attempt
            self._provider_stream_chunks = 0
            self._provider_first_chunk_elapsed_s = None
        elif progress.stage == "post_completed":
            self._provider_post_elapsed_s = progress.elapsed_s
        if hasattr(self, "_transcript"):
            self._log_transcript("provider_request_progress", {
                "actor": "harness",
                "attempt": progress.attempt,
                "stage": progress.stage,
                "elapsed_s": progress.elapsed_s,
                "streaming": progress.streaming,
            })

    def _provider_stream_progress(self, progress: ProviderStreamProgress) -> None:
        """Retain bounded stream evidence for accurate progress reporting."""
        first_chunk = (
            progress.attempt != self._provider_stream_attempt
            or progress.chunk_count == 1
        )
        if first_chunk:
            self._provider_stream_attempt = progress.attempt
            self._provider_first_chunk_elapsed_s = progress.elapsed_s
            if hasattr(self, "_transcript"):
                self._log_transcript("provider_stream_started", {
                    "actor": "harness",
                    "attempt": progress.attempt,
                    "first_chunk_elapsed_s": progress.elapsed_s,
                    "post_elapsed_s": progress.post_elapsed_s,
                    "stream_elapsed_s": progress.stream_elapsed_s,
                })
        self._provider_request_stage = "streaming"
        self._provider_post_elapsed_s = progress.post_elapsed_s
        self._provider_stream_chunks = progress.chunk_count

    def _restored_first_chunk_timeout(self) -> float | None:
        state = self._artifacts.read_json(_LLM_TIMEOUT_STATE_ARTIFACT)
        if (
            state.get("schema") != 1
            or state.get("session_id") != self._artifacts.session_id
        ):
            return None
        value = state.get("next_first_chunk_timeout_s")
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or value <= 0
        ):
            return None
        return float(value)

    def _persist_first_chunk_timeout(self, timeout_s: float) -> None:
        self._artifacts.write_json(_LLM_TIMEOUT_STATE_ARTIFACT, {
            "schema": 1,
            "session_id": self._artifacts.session_id,
            "base_idle_timeout_s": self._llm.request_timeout_s,
            "next_first_chunk_timeout_s": timeout_s,
            "multiplier": 1.5,
        })

    def _agent_system_prompt(self) -> str:
        """Build persistent Agent policy from the accepted typed contract."""
        return build_system_prompt(
            optimization_mode=self._optimization_mode.value,
            measurement_repeat=self._measurement_repeat,
            trial_timeout_s=self._trial_timeout_s,
            constraints=self._constraints,
            measurement_plan=self._discovery.plan.measurement_plan.to_prompt(),
            validation_plan=self._discovery.plan.validation_plan.to_prompt(),
            session_goal="repair" if self._is_repair() else "optimize",
            diagnostic_capabilities=self._executor.diagnostic_prompt_summary(),
            minimum_improvement=self._config.minimum_improvement,
        )

    def _model_settings(self) -> dict:
        return {
            "model": self._config.model,
            "reasoning_effort": self._config.reasoning_effort,
            "observer_model": self._observer.model,
            "observer_reasoning_effort": self._observer.reasoning_effort,
        }

    def _checkpoint_payload(self) -> dict:
        if self._session_contract is None:
            raise RuntimeError("Cannot checkpoint an Agent without a SessionContract")
        return {
            "schema": 1,
            "session_id": self._artifacts.session_id,
            "project_root": str(self._project_dir),
            "phase": "ready_for_strategy",
            "config": {
                **self._model_settings(),
                "cache_enabled": self._runtime.cache.enabled,
                "benchmark_runs": self._config.benchmark_runs,
                "minimum_improvement": self._config.minimum_improvement,
                "trial_timeout_s": self._config.trial_timeout_s,
                "contract": self._session_contract.as_dict(),
            },
            "agent": {
                "state": {
                    **asdict(self._state),
                    "state": self._state.state.name,
                },
                "baseline_output": self._checker.baseline,
                "baseline_samples": list(self._baseline_samples),
                "best_samples": list(self._best_samples),
                "benchmark_observations": list(self._benchmark_observations),
                "measurement_repeat": self._measurement_repeat,
                "locked_trial_timeout_s": self._trial_timeout_s,
                "hypothesis_history": list(self._hypothesis_history),
                "flexible_accepted_ledger": list(getattr(self, "_flexible_accepted_ledger", [])),
                "flexible_rejected_ledger": list(getattr(self, "_flexible_rejected_ledger", [])),
                "flexible_unaccepted_since_commit": int(
                    getattr(self, "_flexible_unaccepted_since_commit", 0)
                ),
                "hypothesis_sequence": self._hypothesis_sequence,
                "blocked_reason": self._blocked_reason,
                "profile_diagnostic": self._profile_diagnostic,
                "repair_baseline_diagnostic": self._repair_baseline_diagnostic,
                "repair_completed": self._repair_completed,
                "llm_request_sequence": self._llm_request_sequence,
                "baseline_execution_log_path": getattr(
                    self, "_baseline_execution_log_path", None
                ),
                "tracked_file_hashes": (
                    self._source_manager.checkpoint_file_hashes()
                ),
                "trunk": self._trunk.as_list(),
                "trunk_tool_evidence": self._trunk.retained_tool_evidence(),
            },
        }

    def _save_checkpoint(self) -> None:
        """Atomically commit executable state at a transaction-free boundary."""
        # Compatibility-only execution plans cannot be safely reconstructed. Normal
        # conversational and headless runs always carry an LLM-authored contract.
        if self._session_contract is None:
            return
        if getattr(self._source_manager, "_in_branch", False):
            raise RuntimeError("Refusing to checkpoint while a source transaction is active")
        self._artifacts.write_json("checkpoint.json", self._checkpoint_payload())
        self._log_transcript("checkpoint", {
            "actor": "harness",
            "phase": "ready_for_strategy",
            "hypothesis_sequence": self._hypothesis_sequence,
            "accepted_changes": self._state.accepted_changes,
        })

    def _restore_checkpoint(self, checkpoint: dict) -> None:
        """Restore an explicit safe-boundary checkpoint, never transcript guesses."""
        if checkpoint.get("schema") != 1:
            raise ValueError("Unsupported session checkpoint schema")
        if checkpoint.get("session_id") != self._artifacts.session_id:
            raise ValueError("Checkpoint belongs to another session")
        if Path(str(checkpoint.get("project_root", ""))).resolve() != self._project_dir:
            raise ValueError("Checkpoint project root does not match this project")
        if checkpoint.get("phase") != "ready_for_strategy":
            raise ValueError("Checkpoint is not at a resumable Agent boundary")
        saved = checkpoint.get("agent")
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint is missing Agent state")
        raw_state = saved.get("state")
        if not isinstance(raw_state, dict):
            raise ValueError("Checkpoint optimization state is invalid")
        from eleos.messages import HotSpot
        self._state = OptimizationState(
            state=AgentState[str(raw_state.get("state", "IDLE"))],
            accepted_changes=int(raw_state.get("accepted_changes", 0)),
            baseline_time_s=float(raw_state.get("baseline_time_s", 0.0)),
            current_time_s=float(raw_state.get("current_time_s", 0.0)),
            best_time_s=float(raw_state.get("best_time_s", 0.0)),
            speedup=float(raw_state.get("speedup", 1.0)),
            hotspots=[HotSpot(**item) for item in raw_state.get("hotspots", [])],
            history=[
                AcceptedChangeRecord(**item) for item in raw_state.get("history", [])
            ],
            target=str(raw_state.get("target", self._target)),
            objective=str(raw_state.get("objective", self._objective)),
        )
        baseline_output = saved.get("baseline_output")
        if not isinstance(baseline_output, str):
            raise ValueError("Checkpoint has no exact baseline correctness output")
        self._checker.set_baseline(baseline_output)
        self._baseline_samples = [float(v) for v in saved.get("baseline_samples", [])]
        self._best_samples = [float(v) for v in saved.get("best_samples", [])]
        self._benchmark_observations = list(saved.get("benchmark_observations", []))
        self._measurement_repeat = int(saved.get("measurement_repeat", 1))
        self._trial_timeout_s = float(saved.get("locked_trial_timeout_s", 0.0))
        self._executor.set_measurement_repeat(self._measurement_repeat)
        self._runtime.set_trial_timeout(self._trial_timeout_s)
        self._hypothesis_history = list(saved.get("hypothesis_history", []))
        self._flexible_accepted_ledger = [
            dict(item)
            for item in saved.get("flexible_accepted_ledger", [])
            if isinstance(item, dict)
        ]
        self._flexible_rejected_ledger = [
            dict(item)
            for item in saved.get("flexible_rejected_ledger", [])
            if isinstance(item, dict)
        ][-12:]
        self._flexible_unaccepted_since_commit = int(
            saved.get("flexible_unaccepted_since_commit", 0)
        )
        self._hypothesis_sequence = int(saved.get("hypothesis_sequence", 0))
        previous_blocker = saved.get("blocked_reason")
        self._blocked_reason = None
        self._profile_diagnostic = saved.get("profile_diagnostic")
        self._repair_baseline_diagnostic = str(
            saved.get("repair_baseline_diagnostic", "(not available)")
        )
        self._repair_completed = bool(saved.get("repair_completed", False))
        self._llm_request_sequence = int(saved.get("llm_request_sequence", 0))
        self._baseline_execution_log_path = saved.get("baseline_execution_log_path")
        self._source_manager.restore_tracked_hashes(
            saved.get("tracked_file_hashes", {})
        )
        trunk = saved.get("trunk")
        if not isinstance(trunk, list):
            raise ValueError("Checkpoint conversation is invalid")
        saved_trunk = Conversation.from_list(trunk)
        self._trunk = Conversation()
        self._trunk.add_system(self._agent_system_prompt(), cache=True)
        self._trunk.messages.extend(
            message for message in saved_trunk.messages if message.role != "system"
        )
        self._trunk.restore_retained_tool_evidence(
            saved.get("trunk_tool_evidence")
        )
        if previous_blocker:
            self._trunk.add_user(
                "The archived session was resumed after this previously recorded "
                f"external blocker: {previous_blocker}. Re-evaluate it from current "
                "evidence before declaring the session blocked again."
            )
        self._initial_baseline = None
        self._initial_validation_count = 0
        self._active_direction = None
        self._resume_ready = True

    def _ensure_control_state(self) -> None:
        """Initialize live-control primitives for lightweight embedded/test agents."""
        if not hasattr(self, "_user_input"):
            self._user_input = UserInputMailbox()
        if not hasattr(self, "_direction_reject_event"):
            self._direction_reject_event = asyncio.Event()
        if not hasattr(self, "_active_direction"):
            self._active_direction = None
        if not hasattr(self, "_direction_rejection_reason"):
            self._direction_rejection_reason = ""
        if not hasattr(self, "_session_finish_event"):
            self._session_finish_event = asyncio.Event()
        if not hasattr(self, "_session_finish_reason"):
            self._session_finish_reason = ""
        if not hasattr(self, "_provider_resume_event"):
            self._provider_resume_event = asyncio.Event()
        if not hasattr(self, "_provider_waiting"):
            self._provider_waiting = False
        if not hasattr(self, "_provider_request_stage"):
            self._provider_request_stage = "idle"
        if not hasattr(self, "_provider_request_attempt"):
            self._provider_request_attempt = 0
        if not hasattr(self, "_provider_post_elapsed_s"):
            self._provider_post_elapsed_s = None
        if not hasattr(self, "_provider_stream_attempt"):
            self._provider_stream_attempt = 0
        if not hasattr(self, "_provider_stream_chunks"):
            self._provider_stream_chunks = 0
        if not hasattr(self, "_provider_first_chunk_elapsed_s"):
            self._provider_first_chunk_elapsed_s = None

    def add_user_context(self, text: str) -> None:
        """Queue user information for the current and future agent conversations."""
        self._ensure_control_state()
        text = text.strip()
        if not text:
            raise ValueError("user context cannot be empty")
        self._user_input.put(text)

    def reject_current_direction(self, reason: str = "") -> str | None:
        """Reject the active strategy direction without involving the LLM."""
        self._ensure_control_state()
        if self._active_direction is None:
            return None
        self._direction_rejection_reason = reason.strip()
        self._direction_reject_event.set()
        return self._active_direction

    def request_finish(self, reason: str = "") -> str | None:
        """Stop new work and finish from the last accepted source baseline."""
        self._ensure_control_state()
        if not self._session_finish_event.is_set():
            self._session_finish_reason = reason.strip()
            self._session_finish_event.set()
            if hasattr(self, "_transcript"):
                self._log_transcript("user_intervention", {
                    "actor": "user",
                    "action": "finish_session",
                    "reason": self._session_finish_reason,
                    "direction": self._active_direction,
                })
        return self._active_direction

    def resume_provider(self) -> bool:
        """Continue a request paused after its automatic reconnect burst."""
        self._ensure_control_state()
        if not self._provider_waiting:
            return False
        self._provider_resume_event.set()
        return True

    async def ask_observer(self, question: str) -> str:
        """Answer a user question from session evidence without touching Worker state."""
        return await self._observer.answer(question)

    async def _wait_for_provider_resume(
        self, error: Exception, state_name: str
    ) -> None:
        """Pause Agent work without ending its branch or durable session."""
        self._ensure_control_state()
        attempts = int(getattr(error, "attempts", 1))
        detail = redact_sensitive_text(str(error))[:1000] or type(error).__name__
        self._provider_waiting = True
        self._provider_resume_event.clear()
        self._state.state = AgentState.BLOCKED
        await self._update_state()
        await self._log(
            f"LLM request failed after {attempts} attempt(s): {detail}. "
            "Agent work is paused; enter any message to retry, or enter /continue "
            "to retry without adding context.",
            role="error",
        )
        resume_wait = asyncio.create_task(self._provider_resume_event.wait())
        context_wait = asyncio.create_task(self._user_input.wait())
        reject_wait = asyncio.create_task(self._direction_reject_event.wait())
        finish_wait = asyncio.create_task(self._session_finish_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {resume_wait, context_wait, reject_wait, finish_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if finish_wait in done:
                self._raise_if_session_finish_requested()
            if reject_wait in done and self._direction_reject_event.is_set():
                self._raise_if_direction_rejected()
        finally:
            self._provider_waiting = False
            self._provider_resume_event.clear()
            for waiter in (resume_wait, context_wait, reject_wait, finish_wait):
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(
                resume_wait, context_wait, reject_wait, finish_wait,
                return_exceptions=True,
            )
        self._log_transcript("provider_resumed", {
            "actor": "user",
            "state": state_name,
            "with_context": self._user_input.has_pending(),
        })

    async def _drain_user_context(
        self, conversation: Conversation, state_name: str
    ) -> bool:
        """Inject queued user information into the active fork and durable trunk."""
        self._ensure_control_state()
        items = self._user_input.drain()
        if not items:
            return False
        for text in items:
            message = RUNTIME_CONTEXT_PREFIX + text
            self._trunk.add_user(message)
            if conversation is not self._trunk:
                conversation.add_user(message)
            self._log_transcript("user_intervention", {
                "actor": "user",
                "action": "context",
                "state": state_name,
                "text": text,
                "direction": self._active_direction,
            })
        await self._log(
            f"  Applied {len(items)} user context update(s) to the active work.",
            role="system",
        )
        return True

    def _raise_if_direction_rejected(self) -> None:
        self._ensure_control_state()
        if self._active_direction is not None and self._direction_reject_event.is_set():
            raise _DirectionRejected(self._direction_rejection_reason)

    def _raise_if_session_finish_requested(self) -> None:
        self._ensure_control_state()
        if self._session_finish_event.is_set():
            raise _SessionFinishRequested(self._session_finish_reason)

    async def _await_rejectable(self, awaitable):
        """Cancel a branch operation promptly when the user rejects its direction."""
        self._ensure_control_state()
        task = asyncio.create_task(awaitable)
        reject_wait = asyncio.create_task(self._direction_reject_event.wait())
        finish_wait = asyncio.create_task(self._session_finish_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {task, reject_wait, finish_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if finish_wait in done:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self._raise_if_session_finish_requested()
            if reject_wait in done and self._direction_reject_event.is_set():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self._raise_if_direction_rejected()
            return await task
        finally:
            for waiter in (reject_wait, finish_wait):
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(reject_wait, finish_wait, return_exceptions=True)

    def _log_transcript(self, event_type: str, data: dict) -> None:
        """Append a structured event to the LLM transcript log (.eleos/transcript.jsonl)."""
        import time as _time
        self._transcript.record(event_type, {"ts": _time.time(), **data})

    def _persist_benchmark_observation(self, observation: dict) -> None:
        self._benchmark_observations.append(observation)
        if hasattr(self, "_artifacts"):
            self._artifacts.append_jsonl(
                "benchmark-observations.jsonl", observation
            )
        else:
            with self._benchmark_observations_path.open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(observation, ensure_ascii=False) + "\n")

    def _record_target_measurement(self, observation: dict) -> None:
        observation.update({
            "context": self._measurement_context,
            "hypothesis_id": f"{self._artifacts.session_id}-h{self._hypothesis_sequence:04d}",
            "reference_version": self._state.accepted_changes,
            "reference_samples": list(self._best_samples),
            "environment": capture_benchmark_environment(),
        })
        self._persist_benchmark_observation(observation)

    async def _write_preflight(self) -> None:
        """Persist the autonomous discovery result before modifying the project."""
        plan = self._discovery.plan
        baseline = self._initial_baseline
        execution_log_path: str | None = None
        if baseline is not None and baseline.execution_log:
            path = self._artifacts.write_text(
                "preflight-execution.log",
                redact_sensitive_text(baseline.execution_log),
            )
            execution_log_path = str(
                path.relative_to(self._discovery.project_root)
            ).replace("\\", "/")
        self._baseline_execution_log_path = execution_log_path
        payload = {
            "session_id": self._artifacts.session_id,
            "session_started_at": self._artifacts.started_at,
            "project_root": str(self._discovery.project_root),
            "project_type": plan.metadata.get("project_type", "unspecified"),
            "target": plan.target,
            "session_goal": "repair" if self._is_repair() else "optimize",
            "objective": self._objective,
            "optimization_mode": self._optimization_mode.value,
            "constraints": list(self._constraints),
            "repository": self._discovery.repository,
            "benchmark_environment": capture_benchmark_environment(),
            "baseline_evidence": (
                {
                    "expected_failure": self._is_repair(),
                    "exit_code": baseline.exit_code,
                    "timed_out": baseline.timed_out,
                    "wall_time_s": baseline.wall_time_s,
                    "external_wall_time_s": baseline.external_wall_time_s,
                    "failure_phase": baseline.failure_phase,
                    "stdout": redact_sensitive_text(baseline.stdout[-4000:]),
                    "stderr": redact_sensitive_text(baseline.stderr[-4000:]),
                    "execution_log": execution_log_path,
                }
                if baseline is not None else None
            ),
            "inventory": list(self._discovery.inventory),
            "plan": {
                "run": plan.run.as_dict(),
                "tests": [command.as_dict() for command in plan.tests],
                "validation_plan": plan.validation_plan.as_dict(),
                "build_inputs": list(plan.build_inputs),
                "artifacts": list(plan.artifacts),
                "metadata": plan.metadata,
                "measurement_plan": (
                    plan.measurement_plan.as_dict()
                    if plan.measurement_plan is not None else None
                ),
            },
        }
        self._artifacts.write_json("preflight.json", payload)

    async def _log_tool_call(
        self,
        tc: "ToolCall",
        result: str,
        *,
        initiated_by: str = "harness",
        request_id: str | None = None,
    ) -> None:
        """Log a tool call with structured, readable formatting by tool type."""
        name = tc.name
        args = tc.arguments
        error_type: str | None = None
        if result.startswith("Error:"):
            marker = "Error: ["
            if result.startswith(marker) and "]" in result[len(marker):]:
                error_type = result[len(marker):].split("]", 1)[0]
        self._log_transcript("tool_interaction", {
            "initiated_by": initiated_by,
            "request_id": request_id,
            "state": self._state.state.name.lower(),
            "name": name,
            "arguments": args,
            "result": result,
            "result_status": "error" if result.startswith("Error:") else "ok",
            "error_type": error_type,
        })
        if error_type == "tool_unavailable_in_phase":
            await self._log(f"  {result}", role="agent")
            return

        if name == "read_file":
            path = args.get("path", "?")
            offset = args.get("offset")
            limit = args.get("limit")
            if offset is not None or limit is not None:
                range_str = f" (offset {offset or 0}, limit {limit or 'end'})"
            else:
                start = args.get("start_line")
                end = args.get("end_line")
                range_str = f" (lines {start}-{end})" if start or end else ""
            await self._log(f"  📖 READ {path}{range_str}", role="system")

        elif name == "edit_file":
            path = args.get("path", "?")
            if result == "OK":
                edits = args.get("edits")
                if isinstance(edits, list):
                    await self._log(f"  ✏️  EDIT {path} ({len(edits)} edits)", role="system")
                    for item in edits[:3]:
                        diff_line = _first_diff_line(item.get("search", ""), item.get("replace", ""))
                        if diff_line:
                            await self._log(f"     - {diff_line[0]}", role="system")
                            await self._log(f"     + {diff_line[1]}", role="system")
                else:
                    search = args.get("search", "")
                    replace = args.get("replace", "")
                    await self._log(f"  ✏️  EDIT {path}", role="system")
                    diff_line = _first_diff_line(search, replace)
                    if diff_line:
                        await self._log(f"     - {diff_line[0]}", role="system")
                        await self._log(f"     + {diff_line[1]}", role="system")
            else:
                await self._log(f"  ❌ EDIT FAILED {path}: {result}", role="error")

        elif name == "create_file":
            path = args.get("path", "?")
            content = args.get("content", "")
            lines = content.count("\n") + 1
            await self._log(f"  📝 CREATE {path} ({lines} lines)", role="system")

        elif name == "revert_edits":
            await self._log(f"  ↩️  REVERT {result[:200]}", role="system")

        elif name == "run_target":
            label = self._discovery.plan.measurement_plan.description
            await self._log(f"  🚀 RUN {label}", role="system")
            # Parse the JSON result for clean display
            try:
                import json as _json
                data = _json.loads(result)
                exit_code = data.get("exit_code", "?")
                wall_time = data.get("wall_time_s", "?")
                verified = data.get("verification_passed")
                matches = data.get("stdout_matches_baseline")
                status = "✓ verified" if verified else (
                    "✗ verification failed" if verified is False
                    else ("✗ output mismatch" if matches is False else "")
                )
                if exit_code == 0:
                    await self._log(f"     → {wall_time}s {status}", role="system")
                else:
                    stderr = data.get("stderr", "")[:200]
                    await self._log(f"     → FAILED (exit {exit_code}): {stderr}", role="error")
            except Exception:
                await self._log(f"     → {result[:200]}", role="system")

        elif name == "run_shell":
            command = str(args.get("command", "")).strip().replace("\n", " ")
            shown = command[:160] + ("..." if len(command) > 160 else "")
            await self._log(f"  SHELL {shown}", role="system")
            try:
                import json as _json
                data = _json.loads(result)
                timed_out = bool(data.get("timed_out"))
                status = "timeout" if timed_out else f"exit {data.get('exit_code', '?')}"
                await self._log(
                    f"     {status}; {data.get('wall_time_s', '?')}s; "
                    f"cwd={data.get('cwd', '?')}",
                    role="error" if timed_out or data.get("exit_code") != 0 else "system",
                )
                preview = "\n".join(
                    value for value in (data.get("stdout", ""), data.get("stderr", ""))
                    if value
                )
                for line in preview.rstrip().splitlines()[-3:]:
                    await self._log(f"     {line[:180]}", role="system")
                execution_path = data.get("full_output", {}).get("execution")
                if execution_path:
                    await self._log(f"     full log: {execution_path}", role="system")
            except Exception:
                await self._log(f"     {result[:300]}", role="system")

        elif name == "profile_target":
            await self._log(f"  📊 PROFILE target", role="system")
            try:
                import json as _json
                data = _json.loads(result)
                hotspots = data.get("hotspots", [])
                for h in hotspots[:5]:
                    await self._log(
                        f"     {h['cumulative_time_s']:.4f}s  {h['function']} ({h.get('file', '?')}:{h.get('line', '?')})",
                        role="system",
                    )
            except Exception:
                await self._log(f"     {result[:300]}", role="system")

        elif name == "run_diagnostic":
            action = args.get("action", "?")
            tool = args.get("tool", "platform inventory")
            await self._log(f"  DIAGNOSTIC {action}: {tool}", role="system")
            try:
                import json as _json
                data = _json.loads(result)
                if data.get("error"):
                    await self._log(
                        f"     diagnostic error: {data['error']}", role="error"
                    )
                elif action == "list":
                    available = [
                        item["name"] for item in data.get("tools", [])
                        if item.get("available")
                    ]
                    await self._log(
                        f"     available: {', '.join(available) or 'none'}",
                        role="system",
                    )
                elif action == "run":
                    await self._log(
                        f"     exit {data.get('exit_code', '?')}; "
                        f"artifacts={len(data.get('generated_artifacts', []))}; "
                        "diagnostic only",
                        role="system",
                    )
                elif action == "experiment":
                    for step in (data["probe"], *data["steps"]):
                        await self._log(
                            f"     {step['label']}: {step['status']}"
                            + (f" ({step['failures'][0]})" if step["failures"] else ""),
                            role="error" if step["status"] == "failed" else "system",
                        )
            except Exception:
                await self._log(f"     {result[:300]}", role="system")

        elif name == "list_files":
            path = args.get("path", ".")
            await self._log(f"  📁 LIST {path}", role="system")

        elif name == "search":
            pattern = args.get("pattern", "?")
            await self._log(f"  🔍 SEARCH '{pattern}'", role="system")
            # Show first few matches
            lines = result.strip().split("\n")[:5]
            for line in lines:
                if line.strip():
                    await self._log(f"     {line[:120]}", role="system")

        else:
            await self._log(f"  → {name}({_summarize_args(args)})", role="system")
            preview = result[:200] + "..." if len(result) > 200 else result
            await self._log(f"    ← {preview}", role="system")

    async def _update_state(self) -> None:
        self._log_transcript("state", {
            "state": self._state.state.name.lower(),
            "accepted_changes": self._state.accepted_changes,
            "baseline_time_s": self._state.baseline_time_s,
            "best_time_s": self._state.best_time_s,
        })
        await self._events.emit(
            EventKind.STATE, StateUpdate(state=copy.deepcopy(self._state))
        )

    def _parse_objective(self) -> float:
        """Return the speedup equivalent of the configured typed objective."""
        if self._performance_objective is None:
            return 1.0
        return self._performance_objective.required_speedup(
            self._state.baseline_time_s
        )

    def _gap_description(self) -> str:
        if self._is_repair():
            return "reproducer still fails" if not self._repair_completed else "repaired"
        assert self._performance_objective is not None
        return self._performance_objective.gap_description(
            self._state.baseline_time_s, self._state.best_time_s
        )

    def _objective_met(self) -> bool:
        if self._is_repair():
            return self._repair_completed
        assert self._performance_objective is not None
        return self._performance_objective.is_met(
            self._state.baseline_time_s, self._state.best_time_s
        )

    def _is_repair(self) -> bool:
        return getattr(self, "_session_goal", SessionGoal.OPTIMIZE) is SessionGoal.REPAIR

    def _benchmark_repeat_count(self, wall_time_s: float) -> int:
        if self._config.benchmark_runs > 0:
            return self._config.benchmark_runs
        # Expensive experiments use one sample by default to keep each direction
        # affordable; users can opt into repeated samples with benchmark_runs.
        # This policy uses measured cost, never a project or backend label.
        if wall_time_s >= 30.0:
            return 1
        if wall_time_s < 0.1:
            return 10
        if wall_time_s < 2.0:
            return 5
        return 3

    @staticmethod
    def _timing_samples(result: RunResult) -> list[float]:
        return list(result.all_times) if result.all_times else [result.wall_time_s]

    @staticmethod
    def _external_timing_samples(result: RunResult) -> list[float]:
        if result.all_external_wall_times:
            return list(result.all_external_wall_times)
        if result.external_wall_time_s is not None:
            return [result.external_wall_time_s]
        return []

    @staticmethod
    def _benchmark_block_failure_description(
        variant: str,
        result: RunResult | None,
        error: str | None,
    ) -> str:
        details = [f"{variant} benchmark failed mechanical verification"]
        if result is not None:
            details.extend((
                f"phase={result.failure_phase or 'unknown'}",
                f"exit={result.exit_code}",
                f"timed_out={str(result.timed_out).lower()}",
            ))
            diagnostic = " ".join((result.stderr or result.stdout).strip().split())
            if diagnostic:
                details.append(
                    "stderr_tail="
                    + redact_sensitive_text(diagnostic[-1200:])
                )
        if error:
            details.append(
                "exception=" + redact_sensitive_text(" ".join(error.split())[-600:])
            )
        return "; ".join(details)

    async def _run_benchmark_block(
        self, context: str, variant: str, repeat: int
    ) -> tuple[RunResult, dict] | None:
        """Run and persist one fully verified benchmark block."""
        output = ""
        error: str | None = None
        try:
            output = await self._executor._run_target(repeat=repeat, variant=variant)
        except Exception as exception:
            error = str(exception)
        result = self._executor._last_run_result
        valid = error is None and self._executor._last_run_valid is True and result is not None
        if output:
            await self._log_tool_call(
                ToolCall(
                    id=f"benchmark-{variant}",
                    name="run_target",
                    arguments={"repeat": repeat},
                ),
                output,
                initiated_by="harness",
            )
        if not valid:
            failure = self._benchmark_block_failure_description(
                variant,
                result,
                error,
            )
            self._measurement_failure_description = failure
            await self._log(
                f"  {failure}",
                role="error",
            )
            return None
        return result, self._executor._last_observation

    async def _measure_candidate_against_reference(
        self, context: str
    ) -> CandidateMeasurement | None:
        """Compare candidate state with a freshly restored current-best state."""
        self._measurement_failure_description = None
        if (
            self._state.best_time_s >= 30.0
            and self._best_samples
            and self._executor._last_run_valid is True
            and self._executor._last_run_result is not None
        ):
            candidate_result = self._executor._last_run_result
            candidate_samples = self._timing_samples(candidate_result)
            comparison = self._benchmark_gate.compare(
                self._best_samples, candidate_samples
            )
            reference_result = RunResult(
                stdout="",
                stderr="",
                exit_code=0,
                wall_time_s=comparison.baseline_median_s,
                all_times=list(self._best_samples),
                completed_runs=len(self._best_samples),
            )
            reference_observation = {
                "context": context,
                "variant": "verified prior best",
                "repeat": len(self._best_samples),
                "valid": True,
                "samples": list(self._best_samples),
                "exit_code": 0,
                "error": None,
            }
            await self._log(
                f"  Long-build gate for {context}: comparing the verified "
                "candidate with the prior verified reference; fresh replay skipped."
            )
            return CandidateMeasurement(
                comparison=comparison,
                reference_result=reference_result,
                candidate_result=candidate_result,
                observations=(reference_observation, self._executor._last_observation),
            )

        required = getattr(
            self,
            "_measurement_repeat",
            self._benchmark_repeat_count(self._state.best_time_s),
        )
        await self._log(
            f"  Bracketed benchmark for {context}: fresh reference then candidate, "
            f"{required} run(s) each..."
        )
        checkpoint = self._source_manager.suspend_branch()
        self._executor._invalidate_verification()
        reference_block: tuple[RunResult, dict] | None = None
        try:
            reference_block = await self._run_benchmark_block(
                context, "reference", required
            )
        finally:
            self._source_manager.resume_branch(checkpoint)
            self._executor._invalidate_verification()
        if reference_block is None:
            return None
        candidate_block = await self._run_benchmark_block(
            context, "candidate", required
        )
        if candidate_block is None:
            return None
        reference_result, reference_observation = reference_block
        candidate_result, candidate_observation = candidate_block
        comparison = self._benchmark_gate.compare(
            self._timing_samples(reference_result),
            self._timing_samples(candidate_result),
        )
        return CandidateMeasurement(
            comparison=comparison,
            reference_result=reference_result,
            candidate_result=candidate_result,
            observations=(reference_observation, candidate_observation),
        )

    def _format_profile_json(self) -> str:
        """Format current hotspots as readable text."""
        if not self._state.hotspots:
            return self._profile_diagnostic or "(no profile data)"
        lines = []
        for h in self._state.hotspots[:8]:
            lines.append(
                f"  {h.function} ({h.file}:{h.line}) — "
                f"{h.cumulative_time_s:.4f}s, {h.calls} calls"
            )
        return "\n".join(lines)

    # --- Tool Loop (core mechanism) ---

    async def _complete_with_progress(
        self,
        *,
        state_name: str,
        request_sequence: int,
        **kwargs,
    ):
        """Keep frontends informed while a provider request is pending."""
        self._ensure_control_state()
        self._provider_request_stage = "post_started"
        self._provider_request_attempt = 1
        self._provider_post_elapsed_s = None
        self._provider_stream_attempt = 0
        self._provider_stream_chunks = 0
        self._provider_first_chunk_elapsed_s = None
        task = asyncio.create_task(self._llm.complete(**kwargs))
        reject_wait = asyncio.create_task(self._direction_reject_event.wait())
        finish_wait = asyncio.create_task(self._session_finish_event.wait())
        elapsed_s = 0
        try:
            while True:
                interval_s = self._LLM_PROGRESS_INTERVAL_S
                done, _pending = await asyncio.wait(
                    {task, reject_wait, finish_wait},
                    timeout=interval_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if finish_wait in done:
                    self._raise_if_session_finish_requested()
                if reject_wait in done and self._direction_reject_event.is_set():
                    self._raise_if_direction_rejected()
                if task in done:
                    return await task
                elapsed_s += interval_s
                if self._provider_stream_chunks:
                    post_detail = (
                        f", POST returned at {self._provider_post_elapsed_s:.2f}s"
                        if self._provider_post_elapsed_s is not None else ""
                    )
                    detail = (
                        f"is streaming from the provider ({elapsed_s:g}s; "
                        f"attempt {self._provider_stream_attempt}, "
                        f"{self._provider_stream_chunks} chunks{post_detail}, first chunk at "
                        f"{self._provider_first_chunk_elapsed_s:.2f}s)..."
                    )
                elif self._provider_request_stage == "post_completed":
                    detail = (
                        "has an open provider response stream and is waiting for its "
                        f"first chunk ({elapsed_s:g}s total; attempt "
                        f"{self._provider_request_attempt}, POST returned at "
                        f"{self._provider_post_elapsed_s:.2f}s)..."
                    )
                else:
                    detail = (
                        "is waiting for the provider POST to return "
                        f"({elapsed_s:g}s; attempt {self._provider_request_attempt})..."
                    )
                await self._log(
                    f"  {state_name}: LLM request {request_sequence} {detail}",
                    role="system",
                )
        finally:
            if not task.done():
                task.cancel()
            for waiter in (reject_wait, finish_wait):
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(
                task, reject_wait, finish_wait, return_exceptions=True
            )

    async def _tool_loop(
        self,
        conversation: Conversation,
        state_name: str = "agent",
    ) -> str | None:
        """Run the continuous tool-use loop with mechanical verification gates."""
        tools = get_tools_for_state(state_name)
        discovery = getattr(self, "_discovery", None)
        measurement = discovery.plan.measurement_plan if discovery is not None else None
        if measurement is None or not measurement.observation_commands:
            tools = [
                tool for tool in tools
                if tool["function"]["name"] != "profile_target"
            ]
        allowed_tools = {tool["function"]["name"] for tool in tools}
        request_sequence = 0
        progress = BranchProgress()

        while True:
            request_sequence += 1

            while True:
                new_context = await self._drain_user_context(conversation, state_name)
                if new_context:
                    progress.reset()
                self._raise_if_session_finish_requested()
                self._raise_if_direction_rejected()
                self._llm_request_sequence += 1
                request_id = f"{state_name}-{self._llm_request_sequence}"
                self._log_transcript("llm_request_start", {
                    "actor": "harness",
                    "request_id": request_id,
                    "state": state_name,
                    "request_sequence": request_sequence,
                })
                self._state.state = AgentState.THINKING
                await self._update_state()

                api_messages = conversation.to_api_messages(
                    trailing_status=self._build_flexible_status_ledger(),
                )
                context_stats = conversation.last_api_compaction
                if any(
                    context_stats.get(name, 0)
                    for name in (
                        "tool_results", "tool_arguments", "assistant_messages",
                        "dropped_messages", "dropped_groups",
                    )
                ):
                    self._log_transcript("context_compaction", {
                        "actor": "harness",
                        "request_id": request_id,
                        "state": state_name,
                        **context_stats,
                    })

                reasoning_effort = getattr(self._config, "reasoning_effort", None)
                self._log_transcript("llm_request", {
                    "actor": "llm",
                    "request_id": request_id,
                    "state": state_name,
                    "request_sequence": request_sequence,
                    "model": self._config.model,
                    "reasoning_effort": reasoning_effort,
                    "messages": api_messages,
                    "prompt_chars": context_stats.get("final_chars", 0),
                })

                try:
                    response = await self._complete_with_progress(
                        state_name=state_name,
                        request_sequence=request_sequence,
                        model=self._config.model,
                        messages=api_messages,
                        tools=tools,
                        temperature=self._config.temperature,
                        drop_params=True,
                        reasoning_effort=reasoning_effort,
                    )
                except Exception as error:
                    self._log_transcript("llm_request_end", {
                        "actor": "harness",
                        "request_id": request_id,
                        "outcome": "waiting_for_provider",
                        "attempts": int(getattr(error, "attempts", 1)),
                        "error": redact_sensitive_text(str(error))[:1000],
                    })
                    await self._wait_for_provider_resume(error, state_name)
                    continue
                break

            tool_calls: list[ToolCall] = []
            for raw_call in response.tool_calls:
                arguments = raw_call.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                tool_calls.append(ToolCall(
                    id=raw_call["id"], name=raw_call["name"], arguments=arguments
                ))

            usage_data = response.usage or None
            self._log_transcript("llm_response", {
                "actor": "llm",
                "request_id": request_id,
                "state": state_name,
                "request_sequence": request_sequence,
                "content": response.content,
                "tool_calls": [
                    {"name": tc.name, "arguments": tc.arguments}
                    for tc in tool_calls
                ] if tool_calls else None,
                "usage": usage_data,
                "cache_hit": response.cache_hit,
            })

            if response.cache_hit:
                await self._events.emit(EventKind.CACHE, {"namespace": "llm", "hit": True})

            content = response.content or None
            conversation.add_assistant(content=content, tool_calls=tool_calls or None)

            if content:
                await self._events.emit(
                    EventKind.CONTEXT,
                    {"prompt": "(tool loop request)", "response": content},
                )
                if tool_calls:
                    brief = content.strip().split("\n")[0][:120]
                    await self._log(f"  💭 {brief}", role="agent")

            if not tool_calls:
                if content:
                    await self._log(f"  💭 {content[:500]}", role="agent")
                self._log_transcript("llm_request_end", {
                    "actor": "harness",
                    "request_id": request_id,
                    "outcome": "complete",
                })
                return content

            self._state.state = AgentState.OPTIMIZING
            await self._update_state()

            for tc in tool_calls:
                if tc.name not in allowed_tools:
                    result = (
                        f"Error: [tool_unavailable_in_phase] {tc.name} is unavailable."
                    )
                elif tc.name == "recall_tool_result":
                    result = await self._executor.execute(tc, conversation=conversation)
                else:
                    result = await self._await_rejectable(self._executor.execute(tc))
                bounded_result = conversation.add_tool_result(
                    tc.id, tc.name, result
                )
                if len(bounded_result) < len(result):
                    self._log_transcript("context_compaction", {
                        "actor": "harness",
                        "request_id": request_id,
                        "state": state_name,
                        "source": "tool_result",
                        "tool": tc.name,
                        "original_chars": len(result),
                        "final_chars": len(bounded_result),
                    })

                await self._log_tool_call(
                    tc, result, initiated_by="llm", request_id=request_id
                )
                if tc.name == "revert_edits":
                    progress.reset()
                    self._record_flexible_revert_result(result)
                else:
                    progress.observe(tc.name, tc.arguments, result)

            if any(tc.name == "run_target" for tc in tool_calls):
                if await self._handle_flexible_run_target(conversation):
                    self._log_transcript("llm_request_end", {
                        "actor": "harness",
                        "request_id": request_id,
                        "outcome": "repair_completed",
                    })
                    return "REPAIR_COMPLETED"

            self._log_transcript("llm_request_end", {
                "actor": "harness",
                "request_id": request_id,
                "outcome": "tools_executed",
                "tool_count": len(tool_calls),
            })
            review = progress.review()
            if review:
                action, reason = review
                self._log_transcript("branch_progress", {
                    "action": action,
                    "reason": reason,
                    "request_id": request_id,
                })
                await self._log(f"Progress ({action}): {reason}", role="agent")
                conversation.add_user(
                    f"{reason} Stop re-reading files you already inspected — make a concrete "
                    "edit, run a quick check via run_shell, call run_target() to verify, call "
                    "revert_edits() to pivot cleanly, or finish if no high-leverage bottleneck remains."
                )
                progress.reset()

    # --- State: OBSERVE ---

    async def _observe(self) -> bool:
        """Run baseline, capture stdout, profile. Returns False if baseline fails."""
        self._state.state = AgentState.RUNNING
        await self._update_state()
        await self._write_preflight()
        await self._events.emit(EventKind.DISCOVERY, self._discovery)
        await self._log(
            f"Contract describes {self._discovery.plan.metadata.get('project_type', 'unspecified')}; preparing "
            f"{self._discovery.plan.target}..."
        )

        if self._initial_baseline is not None:
            result = self._initial_baseline
            self._initial_baseline = None
            await self._log("Using the validated contract preflight as baseline.")
        else:
            try:
                await self._log("Running baseline...")
                result = await self._runtime.run()
            except Exception as error:
                await self._log(f"Preparation failed: {error}", role="error")
                self._state.state = AgentState.ERROR
                await self._update_state()
                return False

        if (
            not self._is_repair()
            and result.exit_code != 0
        ):
            await self._log(
                f"Baseline failed (exit code {result.exit_code}); the session contract "
                "must be corrected before optimization",
                role="error",
            )
            await self._log(f"stderr: {result.stderr[:500]}", role="error")
            self._state.state = AgentState.ERROR
            await self._update_state()
            return False
        if self._is_repair():
            if result.exit_code == 0 or result.timed_out:
                await self._log(
                    "Repair baseline no longer reproduces the declared bounded failure",
                    role="error",
                )
                self._state.state = AgentState.ERROR
                await self._update_state()
                return False
            await self._log(
                f"Using reproduced failure as repair baseline (exit {result.exit_code})."
            )
            self._repair_baseline_diagnostic = redact_sensitive_text(
                f"failure_phase={result.failure_phase or 'unknown'}\n"
                f"exit_code={result.exit_code}\n"
                f"timed_out={result.timed_out}\n"
                f"wall_time_s={result.wall_time_s:.6f}\n"
                f"stdout_tail:\n{result.stdout[-3000:]}\n"
                f"stderr_tail:\n{result.stderr[-5000:]}\n"
                f"full_execution_log={getattr(self, '_baseline_execution_log_path', None)}\n"
                "Inspect the phase-labelled full execution log before inferring a "
                "failure mechanism when the bounded tails do not contain the workload diagnostics."
            )

        self._checker.set_baseline(result.stdout)

        if self._is_repair():
            await self._log(
                "Candidate success validation is deferred until the reproducer exits "
                "successfully after an edit."
            )
        elif self._discovery.plan.tests and self._initial_validation_count:
            await self._log(
                f"Baseline validation already passed during contract preflight "
                f"({self._initial_validation_count} command(s))."
            )
            self._initial_validation_count = 0
        elif self._discovery.plan.tests:
            await self._log("Running detected correctness tests...")
            test_results = await self._runtime.run_tests()
            validation_steps = self._discovery.plan.validation_plan.steps
            failed = [
                (step, command, test)
                for step, (command, test) in zip(validation_steps, test_results)
                if step.required and (test.exit_code != 0 or test.timed_out)
            ]
            if failed:
                step, command, test = failed[0]
                await self._log(
                    f"Required validation step '{step.purpose}' ({command.label}) failed: "
                    f"{test.stderr[-1000:]}",
                    role="error",
                )
                self._state.state = AgentState.ERROR
                await self._update_state()
                return False
            await self._log(f"Baseline tests passed ({len(test_results)} command(s))")

        measured_cost_s = (
            result.external_wall_time_s
            if result.external_wall_time_s is not None
            else result.wall_time_s
        )
        repeat = (
            1 if self._is_repair()
            else self._benchmark_repeat_count(measured_cost_s)
        )
        baseline_environment = capture_benchmark_environment()
        if repeat > 1:
            await self._log(
                f"Measuring baseline with {repeat} runs for statistical acceptance..."
            )
            result = await self._runtime.run(repeat=repeat)
            baseline_match = not bool(self._checker.verify(result.stdout).diff)
            if (
                result.exit_code != 0
                or result.timed_out
                or not result.outputs_consistent
                or not baseline_match
            ):
                await self._log(
                    "Repeated baseline failed, timed out, or produced unstable output; "
                    "refusing to optimize an unreliable experiment.",
                    role="error",
                )
                self._state.state = AgentState.ERROR
                await self._update_state()
                return False
            await self._log(
                f"Baseline (median of {repeat}): {result.wall_time_s:.4f}s "
                f"(stdev: {(result.time_stdev or 0):.4f}s)"
            )
        else:
            await self._log(f"Baseline: {result.wall_time_s:.4f}s")

        self._executor.set_measurement_repeat(repeat)
        self._measurement_repeat = repeat
        await self._log(
            f"Measurement policy locked: {repeat} run(s) per model-requested "
            "measurement."
        )

        trial_basis_s = (
            result.external_wall_time_s
            if result.external_wall_time_s is not None
            else result.wall_time_s
        )
        self._trial_timeout_s = (
            self._config.trial_timeout_s
            if self._config.trial_timeout_s > 0
            else max(300.0, trial_basis_s * 3.0)
        )
        self._runtime.set_trial_timeout(self._trial_timeout_s)
        timeout_source = (
            "user override"
            if self._config.trial_timeout_s > 0
            else "automatic baseline policy"
        )
        await self._log(
            f"Candidate trial timeout locked at {self._trial_timeout_s:.1f}s "
            f"per non-preparation command ({timeout_source}); lower contract "
            "timeouts remain binding."
        )

        self._state.baseline_time_s = result.wall_time_s
        self._state.current_time_s = result.wall_time_s
        self._state.best_time_s = result.wall_time_s
        self._baseline_samples = self._timing_samples(result)
        self._best_samples = list(self._baseline_samples)
        self._persist_benchmark_observation({
            "context": "session baseline",
            "variant": "baseline",
            "repeat": len(self._baseline_samples),
            "valid": not self._is_repair(),
            "expected_failure": self._is_repair(),
            "samples": list(self._baseline_samples),
            "external_wall_time_samples": self._external_timing_samples(result),
            "exit_code": result.exit_code,
            "error": None,
            "environment": baseline_environment,
        })

        if self._objective_met():
            await self._log(
                "Baseline already meets the objective; skipping profile collection."
            )
            self._trunk.add_system(self._agent_system_prompt(), cache=True)
            return True

        # Profile
        self._state.state = AgentState.PROFILING
        await self._update_state()
        await self._log("Running the contract's observation workflow...")

        measurement = self._discovery.plan.measurement_plan
        if not measurement.observation_commands:
            self._state.hotspots = []
            self._profile_diagnostic = (
                "The session contract declared no observation commands; use the verified "
                "baseline and source inspection."
            )
            await self._update_state()
            await self._log(
                "Using the verified baseline and project inspection; no separate "
                "observation command was declared."
            )
        else:
            profile, profile_cache_hit = await self._runtime.profile(
                top_n=10, repeat=repeat
            )
            await self._events.emit(
                EventKind.CACHE, {"namespace": "profile", "hit": profile_cache_hit}
            )
            if profile_cache_hit:
                await self._log("Profile loaded from content-addressed cache")
            self._state.hotspots = profile.hotspots
            self._profile_diagnostic = profile.diagnostic
            await self._update_state()

            if profile.hotspots:
                top = profile.hotspots[0]
                await self._log(
                    f"Top hotspot: {top.function} ({top.cumulative_time_s:.4f}s)"
                )
            else:
                detail = f": {profile.diagnostic}" if profile.diagnostic else ""
                await self._log(
                    f"Observation source {profile.source} returned diagnostics only{detail}"
                )

        # Build trunk conversation
        self._trunk.add_system(self._agent_system_prompt(), cache=True)

        return True

    # --- Main Loop ---

    @property
    def session_id(self) -> str:
        return self._artifacts.session_id

    async def run(self, *, pause_after_baseline: bool = False) -> None:
        """Execute one optimization session and finalize its provenance manifest."""
        if pause_after_baseline and (self._resume_ready or self._initial_baseline is None or self._session_contract is None):
            raise ValueError("Pausing after baseline requires a fresh, preflighted session")
        model_settings = self._model_settings()
        self._artifacts.mark_running(model_settings=model_settings)
        if self._artifacts.is_resumed:
            self._log_transcript("session_resume", {
                "actor": "harness",
                "resume_count": self._artifacts._manifest.get("resume_count", 1),
                "phase": "ready_for_strategy",
                **model_settings,
            })
        try:
            await self._run_session(pause_after_baseline=pause_after_baseline)
            if pause_after_baseline and self._artifacts.read_checkpoint().get("phase") != "ready_for_strategy":
                raise RuntimeError("Agent baseline initialization did not reach its safe checkpoint")
        except BaseException as error:
            status = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
            self._log_transcript("session_end", {"status": status, "error": redact_sensitive_text(str(error))})
            self._write_conversation_export()
            self._artifacts.finish(
                status,
                summary={"agent_state": self._state.state.name.lower()},
                error=redact_sensitive_text(
                    f"{type(error).__name__}: {error}"
                )[:2000],
            )
            raise
        else:
            status = (
                "paused" if pause_after_baseline
                else "completed" if self._state.state == AgentState.DONE
                else "blocked" if self._state.state == AgentState.BLOCKED
                else "error"
            )
            self._log_transcript("session_end", {"status": status})
            self._write_conversation_export()
            self._artifacts.finish(status, summary={
                "agent_state": self._state.state.name.lower(),
                "baseline_time_s": self._state.baseline_time_s,
                "best_time_s": self._state.best_time_s,
                "objective_met": self._objective_met(),
                "blocked_reason": self._blocked_reason,
                "finish_reason": self._session_finish_reason or None,
            })

    def _write_conversation_export(self) -> None:
        """Render the structured transcript after the final event is recorded."""
        self._transcript.write_markdown({
            "target": self._target,
            "mode": self._optimization_mode.value,
            "goal": "repair" if self._is_repair() else "optimize",
            "objective": self._objective,
            "constraints": list(self._constraints),
            "model": self._config.model,
            "reasoning_effort": self._config.reasoning_effort,
        })

    async def _run_session(self, *, pause_after_baseline: bool = False) -> None:
        """Execute the full optimization state machine."""
        if self._resume_ready:
            self._save_checkpoint()
            await self._log(
                f"Resuming archived session {self._artifacts.session_id} from its "
                "last safe Agent checkpoint."
            )
            await self._update_state()
            await self._run_flexible_cycle()
            return
        await self._log(
            "Eleos — starting repair"
            if self._is_repair() else "Eleos — starting optimization"
        )
        await self._log(f"Target: {self._target}")
        await self._log(f"Objective: {self._objective}")
        await self._log(f"Display category: {self._optimization_mode.value}")
        if self._constraints:
            await self._log("Constraints:")
            for constraint in self._constraints:
                await self._log(f"  - {constraint}")

        # OBSERVE
        if not await self._observe():
            return
        self._save_checkpoint()
        if not pause_after_baseline:
            await self._run_flexible_cycle()

    async def _commit_flexible_acceptance(
        self,
        *,
        candidate_time: float,
        candidate_samples: list[float],
        summary: str,
        repair: bool = False,
    ) -> None:
        """Mechanically commit a verified win and reopen a fresh rollback transaction."""
        provenance = self._source_manager.branch_provenance()
        self._hypothesis_sequence += 1
        seq = self._hypothesis_sequence
        hypothesis_id = f"{self._artifacts.session_id}-h{seq:04d}"
        speedup = (
            self._state.baseline_time_s / candidate_time
            if not repair and candidate_time > 0
            else None
        )
        edited_files = sorted(
            {
                edit["path"]
                for edit in (provenance or {}).get("edits", [])
                if isinstance(edit, dict) and isinstance(edit.get("path"), str)
            }
        )
        scope = ", ".join(edited_files) if edited_files else "flexible checkpoint"
        self._source_manager.commit_branch()
        self._state.accepted_changes += 1
        if repair:
            self._repair_completed = True
        else:
            self._state.best_time_s = candidate_time
            self._state.current_time_s = candidate_time
            self._state.speedup = speedup or 1.0
            self._best_samples = list(candidate_samples)
        self._state.history.append(AcceptedChangeRecord(
            sequence=self._state.accepted_changes,
            wall_time_s=0.0 if repair else candidate_time,
            speedup=1.0 if repair else (speedup or 1.0),
            correct=True,
            description=f"{summary} [{scope}]",
        ))
        self._hypothesis_history.append(
            f"v{self._state.accepted_changes}: {summary}"
        )
        accepted_ledger = getattr(self, "_flexible_accepted_ledger", None)
        if accepted_ledger is None:
            accepted_ledger = []
            self._flexible_accepted_ledger = accepted_ledger
        accepted_ledger.append({
            "version": self._state.accepted_changes,
            "time_s": None if repair else round(candidate_time, 4),
            "speedup": None if speedup is None else round(speedup, 2),
            "files": edited_files[:8],
            "summary": summary[:160],
        })
        self._flexible_unaccepted_since_commit = 0
        if provenance:
            provenance.update({
                "hypothesis_sequence": seq,
                "direction": f"Flexible checkpoint v{self._state.accepted_changes} ({scope})",
                "outcome": "accepted",
                "description": summary,
                "candidate_id": f"checkpoint-v{self._state.accepted_changes}",
            })
            self._artifacts.append_jsonl("branch-provenance.jsonl", provenance)
        self._hypothesis_library.save(HypothesisRecord(
            hypothesis_id=hypothesis_id,
            session_id=self._artifacts.session_id,
            sequence=seq,
            target=self._target,
            optimization_mode=self._optimization_mode.value,
            objective=self._objective,
            direction=f"Flexible checkpoint v{self._state.accepted_changes} ({scope})",
            status="accepted",
            description=summary,
            baseline_time_s=self._state.baseline_time_s,
            candidate_time_s=None if repair else candidate_time,
            speedup=speedup,
            scope=scope,
            summary=summary,
        ))
        self._save_checkpoint()
        await self._update_state()
        await self._log(
            f"  ✅ ACCEPTED & COMMITTED checkpoint v{self._state.accepted_changes}: {summary}",
            role="agent",
        )
        if not repair:
            self._source_manager.begin_branch(f"flexible-v{self._state.accepted_changes}")

    async def _handle_flexible_run_target(self, conversation: Conversation) -> bool:
        """Mechanically gate a run_target call inside the flexible continuous loop.

        Returns True only when a repair session has been verified and committed.
        """
        if not self._source_manager.has_branch_changes():
            conversation.add_user(
                "No transactional edit_file/create_file changes are present to accept. "
                "Apply source changes via edit_file/create_file before running run_target()."
            )
            return False
        if self._executor._last_run_valid is not True:
            self._record_flexible_unaccepted(
                kind="verification_failed",
                files=self._source_manager.branch_modified_files(),
                time_s=None,
                reason="run_target failed mechanical verification",
            )
            conversation.add_user(
                "run_target failed mechanical verification (verification_passed=false). "
                "Its timing is invalid and nothing was committed. Inspect the failure, fix it "
                "in place, or call revert_edits() to restore the last accepted checkpoint."
            )
            return False

        last_result = self._executor._last_run_result
        if self._is_repair():
            await self._commit_flexible_acceptance(
                candidate_time=getattr(last_result, "wall_time_s", 0.0),
                candidate_samples=[],
                summary="Verified repair passed reproducer, exact baseline output, and validation.",
                repair=True,
            )
            return True

        context = f"flexible trial v{self._state.accepted_changes + 1}"
        measurement = await self._measure_candidate_against_reference(context)
        if measurement is None:
            detail = self._measurement_failure_description or "benchmark gate failed"
            self._record_flexible_unaccepted(
                kind="measurement_failed",
                files=self._source_manager.branch_modified_files(),
                time_s=None,
                reason=detail,
            )
            conversation.add_user(
                f"Mechanical benchmark comparison could not complete ({detail}). "
                "Nothing was committed. Fix the issue or call revert_edits()."
            )
            return False

        comparison = measurement.comparison
        cand_time = comparison.candidate_median_s
        ref_time = comparison.baseline_median_s
        if comparison.accepted:
            total_speedup = (
                self._state.baseline_time_s / cand_time if cand_time > 0 else 1.0
            )
            summary = (
                f"{ref_time:.4f}s → {cand_time:.4f}s "
                f"({total_speedup:.2f}x vs baseline {self._state.baseline_time_s:.4f}s)"
            )
            await self._commit_flexible_acceptance(
                candidate_time=cand_time,
                candidate_samples=self._timing_samples(measurement.candidate_result),
                summary=summary,
                repair=False,
            )
            gap = self._gap_description()
            conversation.add_user(
                f"ACCEPTED & COMMITTED as checkpoint v{self._state.accepted_changes}: "
                f"{cand_time:.4f}s ({total_speedup:.2f}x vs initial baseline "
                f"{self._state.baseline_time_s:.4f}s; {gap}). "
                "Your working tree is now the locked baseline checkpoint. "
                "Continue directly to the next highest-leverage optimization (or summarize and "
                "stop if the objective is well-met and no major bottleneck remains)."
            )
            return False

        self._record_flexible_unaccepted(
            kind="not_accepted",
            files=self._source_manager.branch_modified_files(),
            time_s=cand_time,
            reason=comparison.reason,
        )
        conversation.add_user(
            f"run_target passed correctness checks but was NOT accepted by the benchmark gate "
            f"({cand_time:.4f}s vs current best {ref_time:.4f}s: {comparison.reason}). "
            "Nothing was committed and your uncommitted edits are still in place. "
            "Either diagnose WHY it was slower via quick run_shell checks and refine in place, "
            "or call revert_edits() to restore checkpoint "
            f"v{self._state.accepted_changes} and try a different high-leverage mechanism."
        )
        return False

    def _record_flexible_unaccepted(
        self,
        *,
        kind: str,
        files: list[str],
        time_s: float | None,
        reason: str,
    ) -> None:
        """Record a bounded mechanical summary of a rejected/failed/reverted flexible attempt."""
        ledger = getattr(self, "_flexible_rejected_ledger", None)
        if ledger is None:
            ledger = []
            self._flexible_rejected_ledger = ledger
        file_list = list(files[:6])
        after_v = self._state.accepted_changes
        if (
            kind == "reverted"
            and ledger
            and ledger[-1].get("after_v") == after_v
            and ledger[-1].get("files") == file_list
            and not ledger[-1].get("reverted")
        ):
            ledger[-1]["reverted"] = True
            return
        ledger.append({
            "kind": kind,
            "after_v": after_v,
            "time_s": None if time_s is None else round(time_s, 4),
            "files": file_list,
            "reason": " ".join(reason.split())[:120],
            "reverted": kind == "reverted",
        })
        if len(ledger) > 12:
            del ledger[:-12]
        self._flexible_unaccepted_since_commit = (
            int(getattr(self, "_flexible_unaccepted_since_commit", 0)) + 1
        )

    def _record_flexible_revert_result(self, tool_result: str) -> None:
        """Parse revert_edits output and record non-empty rollbacks in the mechanical ledger."""
        try:
            payload = json.loads(tool_result)
        except (TypeError, ValueError):
            return
        reverted = payload.get("reverted_files") if isinstance(payload, dict) else None
        if not isinstance(reverted, list) or not reverted:
            return
        files = [str(item) for item in reverted if isinstance(item, str)]
        if files:
            self._record_flexible_unaccepted(
                kind="reverted",
                files=files,
                time_s=None,
                reason="reverted before acceptance",
            )

    def _build_flexible_status_ledger(self) -> str:
        """Render a compact, mechanical ground-truth ledger appended after conversation history.

        Placed at the tail of each provider request so earlier context stays cacheable
        while ultra-long sessions never lose track of accepted checkpoints, dirty files,
        or previously reverted attempts after sliding-window eviction.
        """
        lines = ["[Session State Ledger — Mechanical Ground Truth]"]
        accepted_count = self._state.accepted_changes
        if self._is_repair():
            status = "verified" if self._repair_completed else "open"
            lines.append(f"- Mode: repair | Accepted Checkpoints: v{accepted_count} | Status: {status}")
        else:
            baseline = self._state.baseline_time_s
            best = self._state.best_time_s
            speedup = (baseline / best) if best > 0 else 1.0
            gap_text = (
                self._gap_description()
                if getattr(self, "_performance_objective", None) is not None
                else str(getattr(self, "_objective", "") or "open")
            )
            lines.append(
                f"- Mode: optimize | Baseline: {baseline:.4f}s | "
                f"Current Best: v{accepted_count} {best:.4f}s ({speedup:.2f}x) | "
                f"Gap: {gap_text}"
            )

        accepted_ledger = list(getattr(self, "_flexible_accepted_ledger", []))
        if accepted_ledger:
            shown = accepted_ledger[-12:]
            header = (
                f"- Accepted Checkpoints ({len(accepted_ledger)} total, showing last {len(shown)}):"
                if len(accepted_ledger) > len(shown)
                else f"- Accepted Checkpoints ({len(accepted_ledger)}):"
            )
            lines.append(header)
            for item in shown:
                ver = item.get("version", "?")
                files = ", ".join(item.get("files") or []) or "(no file diff)"
                if item.get("time_s") is not None:
                    sp = item.get("speedup")
                    sp_text = f" ({sp:.2f}x)" if isinstance(sp, (int, float)) else ""
                    lines.append(f"  - v{ver}: {item['time_s']:.4f}s{sp_text} [{files}]")
                else:
                    lines.append(f"  - v{ver}: {item.get('summary', 'accepted')} [{files}]")
        elif self._hypothesis_history:
            shown_hist = self._hypothesis_history[-8:]
            lines.append(f"- Accepted Checkpoints ({len(self._hypothesis_history)}):")
            for entry in shown_hist:
                lines.append(f"  - {entry[:160]}")

        uncommitted = (
            self._source_manager.branch_modified_files()
            if hasattr(self, "_source_manager") and hasattr(self._source_manager, "branch_modified_files")
            else []
        )
        if uncommitted:
            shown_dirty = ", ".join(uncommitted[:10])
            suffix = f" (+{len(uncommitted) - 10} more)" if len(uncommitted) > 10 else ""
            lines.append(f"- Uncommitted Working-Tree Edits (since v{accepted_count}): {shown_dirty}{suffix}")
        else:
            lines.append(f"- Uncommitted Working-Tree Edits (since v{accepted_count}): (clean — matches v{accepted_count})")

        rejected_ledger = list(getattr(self, "_flexible_rejected_ledger", []))
        if rejected_ledger:
            lines.append(
                "- Recent Unaccepted / Reverted Attempts "
                "(do not repeat the same mechanism without new differentiating evidence):"
            )
            for item in rejected_ledger[-8:]:
                after_v = item.get("after_v", "?")
                files = ", ".join(item.get("files") or []) or "(no files)"
                kind = str(item.get("kind", "rejected"))
                if item.get("time_s") is not None:
                    tag = "not accepted, reverted" if item.get("reverted") else "not accepted"
                    detail = f"{item['time_s']:.4f}s ({tag})"
                elif kind == "reverted":
                    detail = "reverted"
                else:
                    tag = f"{kind}, reverted" if item.get("reverted") else kind
                    reason = item.get("reason") or ""
                    detail = f"{tag}: {reason}" if reason else tag
                lines.append(f"  - after v{after_v}: {detail} [{files}]")

        unaccepted_streak = int(getattr(self, "_flexible_unaccepted_since_commit", 0))
        if (
            not self._is_repair()
            and unaccepted_streak >= 3
            and getattr(self, "_performance_objective", None) is not None
            and self._objective_met()
        ):
            lines.append(
                f"- Progress Note: Objective is already met (v{accepted_count} = "
                f"{self._state.best_time_s:.4f}s) with {unaccepted_streak} consecutive "
                "unaccepted or reverted attempt(s) since the last commit. Continue only if "
                "you have a materially different high-leverage structural mechanism; otherwise "
                "revert any unneeded uncommitted edits, stop calling tools, and present a concise summary."
            )
        return "\n".join(lines)

    async def _run_flexible_cycle(self) -> None:
        """Run the streamlined single-loop engineering session with mechanical checkpoints."""
        self._ensure_control_state()
        if self._objective_met() and self._is_repair():
            await self._log(
                f"Objective already satisfied by baseline: {self._gap_description()}",
                role="agent",
            )
            self._state.state = AgentState.DONE
            await self._update_state()
            return

        if not self._resume_ready or not self._trunk.messages:
            self._trunk = Conversation()
            self._trunk.add_system(self._agent_system_prompt(), cache=True)
            tracked_files = tuple(sorted(self._source_manager.get_tracked_files()))
            visible_files = list(dict.fromkeys((*tracked_files, *self._discovery.inventory[:80])))
            file_listing = "\n".join(visible_files) or "(expand relevant paths with list_files/search)"
            self._trunk.add_user(
                build_kickoff_message(
                    target=self._target,
                    workload=self._workload,
                    objective=self._objective,
                    baseline_time=self._state.baseline_time_s,
                    best_time=self._state.best_time_s,
                    gap=self._gap_description(),
                    project_context=self._discovery.to_strategy_prompt(),
                    file_listing=file_listing,
                    baseline_log_path=getattr(self, "_baseline_execution_log_path", None),
                    session_goal="repair" if self._is_repair() else "optimize",
                    failure_evidence=getattr(self, "_repair_baseline_diagnostic", "(not available)"),
                ),
                cache=True,
            )
        else:
            self._trunk.add_user(
                f"Session resumed cleanly at checkpoint v{self._state.accepted_changes} "
                f"(baseline {self._state.baseline_time_s:.4f}s, best {self._state.best_time_s:.4f}s; "
                f"{self._gap_description()}). Continue optimizing from this verified baseline."
            )

        await self._log("\n--- Engineering Loop ---", role="agent")
        self._state.state = AgentState.OPTIMIZING
        await self._update_state()
        self._source_manager.begin_branch(f"checkpoint-v{self._state.accepted_changes}")
        self._active_direction = f"checkpoint-v{self._state.accepted_changes}"
        final_reply: str | None = None
        try:
            while True:
                try:
                    final_reply = await self._tool_loop(self._trunk, "agent")
                    break
                except _DirectionRejected as rejected:
                    self._direction_reject_event.clear()
                    reverted = self._source_manager.revert_branch_changes()
                    self._executor._invalidate_verification()
                    if reverted:
                        self._record_flexible_unaccepted(
                            kind="reverted",
                            files=reverted,
                            time_s=None,
                            reason=f"rejected by user: {rejected}" if str(rejected) else "rejected by user",
                        )
                    reason = str(rejected) or "user requested pivot"
                    await self._log(
                        f"Rejected active uncommitted attempt ({reason}); restored checkpoint v{self._state.accepted_changes}.",
                        role="agent",
                    )
                    self._trunk.add_user(
                        f"User rejected the active uncommitted attempt ({reason}). "
                        f"Uncommitted edits were rolled back to checkpoint v{self._state.accepted_changes}. "
                        "Pivot cleanly to a different approach."
                    )
        except _SessionFinishRequested:
            await self._log(
                "Finishing at user request; rolling back uncommitted edits to the last accepted checkpoint.",
                role="agent",
            )
        finally:
            self._active_direction = None
            if self._source_manager.branch_active:
                self._source_manager.end_branch()

        if final_reply and final_reply.strip().upper().startswith("BLOCKED:"):
            self._blocked_reason = final_reply.strip()[len("BLOCKED:"):].strip()
        self._state.state = (
            AgentState.BLOCKED
            if self._blocked_reason and not self._objective_met()
            else AgentState.DONE
        )
        self._save_checkpoint()
        await self._update_state()

        final_x = (
            self._state.baseline_time_s / self._state.best_time_s
            if self._state.best_time_s > 0
            else 1.0
        )
        if self._is_repair():
            if self._repair_completed:
                await self._log("\nDone. Repair verified.")
            elif self._blocked_reason:
                await self._log(f"\nRepair blocked: {self._blocked_reason}")
        else:
            await self._log(
                f"\nDone. Best: {self._state.best_time_s:.4f}s "
                f"({final_x:.2f}x speedup, {self._state.accepted_changes} accepted checkpoint(s))"
            )
        await self._write_report(final_x)
        await self._write_cache_stats()

    async def _write_cache_stats(self) -> None:
        """Persist cache effectiveness so cost regressions are visible."""
        runtime = self._runtime.cache.stats
        llm = self._llm.cache.stats
        observer_llm = self._observer.cache_stats
        payload = {
            "session_id": self._artifacts.session_id,
            "runtime": {
                "hits": runtime.hits,
                "misses": runtime.misses,
                "writes": runtime.writes,
                "corruptions": runtime.corruptions,
            },
            "llm": {
                "hits": llm.hits,
                "misses": llm.misses,
                "writes": llm.writes,
                "corruptions": llm.corruptions,
            },
            "observer_llm": {
                "hits": observer_llm.hits,
                "misses": observer_llm.misses,
                "writes": observer_llm.writes,
                "corruptions": observer_llm.corruptions,
            },
            "discovery": self._executor.discovery_cache_stats,
        }
        self._artifacts.write_json("cache-stats.json", payload)
        await self._log(
            f"Cache: LLM {llm.hits} hit(s)/{llm.misses} miss(es); "
            f"runtime {runtime.hits} hit(s)/{runtime.misses} miss(es); "
            f"discovery {self._executor.discovery_cache_stats['hits']} hit(s)/"
            f"{self._executor.discovery_cache_stats['misses']} miss(es)"
        )

    # --- Report Generation ---

    async def _write_report(self, final_speedup: float) -> None:
        """Generate .eleos/report.md with optimization session summary."""
        import difflib

        met = self._objective_met()

        lines = [
            f"# {'Repair' if self._is_repair() else 'Optimization'} Report: "
            f"`{self._target}`\n",
            f"- **Session ID**: `{self._artifacts.session_id}`",
            f"- **Started**: {self._artifacts.started_at}",
            "",
            f"## Result\n",
            f"- **Baseline evidence**: "
            f"{'reproduced failure' if self._is_repair() else f'{self._state.baseline_time_s:.4f}s'}",
            f"- **Result**: "
            f"{'reproducer and validation pass' if self._repair_completed else f'{self._state.best_time_s:.4f}s'}",
            *(
                [
                    "- **Stopped by user**: "
                    + (self._session_finish_reason or "finish requested")
                ]
                if self._session_finish_event.is_set() else []
            ),
            f"- **Objective**: {self._objective} {'✓ MET' if met else '✗ NOT MET'}",
            *(
                [f"- **Blocked**: {self._blocked_reason}"]
                if self._blocked_reason else []
            ),
            f"- **Display category**: {self._optimization_mode.value}",
            f"- **Benchmark samples**: baseline {len(self._baseline_samples)}, best {len(self._best_samples)}",
            "- **Acceptance protocol**: "
            + (
                "failing reproducer to successful exit with exact output and validation"
                if self._is_repair()
                else "fresh reference block then exact candidate block (C-R-C bracket)"
            ),
            f"- **Benchmark observations**: {len(self._benchmark_observations)} block(s) in "
            f"`.eleos/sessions/{self._artifacts.session_id}/benchmark-observations.jsonl`",
            f"- **Minimum accepted improvement**: {self._config.minimum_improvement * 100:.2f}%",
            "",
        ]
        if not self._is_repair():
            lines[5] = f"- **Baseline**: {self._state.baseline_time_s:.4f}s"
            lines[6] = f"- **Best**: {self._state.best_time_s:.4f}s"
            lines.insert(7, f"- **Speedup**: {final_speedup:.2f}x")

        if self._constraints:
            lines.append("## Binding Constraints\n")
            lines.extend(f"- {constraint}" for constraint in self._constraints)
            lines.append("")

        if self._state.history:
            lines.append("## Accepted Changes\n")
            lines.append("| Change | Time (s) | Speedup | Description |")
            lines.append("|--------|----------|---------|-------------|")
            for rec in self._state.history:
                lines.append(
                    f"| {rec.sequence} | {rec.wall_time_s:.4f} | {rec.speedup:.2f}x | {rec.description} |"
                )
            lines.append("")

        lines.append("## Checkpoint Outcomes\n")
        if self._hypothesis_history:
            lines.append("\n\n".join(self._hypothesis_history))
        else:
            lines.append(
                "No repair attempts were recorded in this session."
                if self._is_repair()
                else "No optimization checkpoints were accepted in this session."
            )
        lines.append("")

        original_snap = self._source_manager.get_snapshot("original")
        diff_parts: list[str] = []
        if original_snap:
            for relative_path, original_content in original_snap.files.items():
                target_path = self._source_manager.resolve(relative_path)
                if not target_path.exists():
                    continue
                current_content = target_path.read_text(encoding="utf-8")
                if current_content == original_content:
                    continue
                diff_parts.extend(difflib.unified_diff(
                    (
                        [] if original_content is None
                        else original_content.splitlines(keepends=True)
                    ),
                    current_content.splitlines(keepends=True),
                    fromfile=(
                        "/dev/null" if original_content is None
                        else f"a/{relative_path}"
                    ),
                    tofile=f"b/{relative_path}",
                ))
        if diff_parts:
            lines.append("## Final Diff\n")
            lines.append("```diff")
            lines.append("".join(diff_parts).rstrip())
            lines.append("```")
            lines.append("")

        archived = self._artifacts.write_text("report.md", "\n".join(lines))
        await self._log(
            "Report written to .eleos/report.md and archived at "
            f"{archived.relative_to(self._project_dir)}"
        )

def _summarize_args(args: dict) -> str:
    """Create a short summary of tool call arguments for logging."""
    parts = []
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 50:
            v = v[:47] + "..."
        parts.append(f"{k}={v!r}")
    return ", ".join(parts)


def _first_diff_line(search: str, replace: str) -> tuple[str, str] | None:
    """Find the first line that differs between search and replace."""
    s_lines = search.split("\n")
    r_lines = replace.split("\n")
    for s_line, r_line in zip(s_lines, r_lines):
        if s_line != r_line:
            return (s_line[:80], r_line[:80])
    if len(s_lines) != len(r_lines):
        if len(r_lines) > len(s_lines):
            return ("(end)", r_lines[len(s_lines)][:80])
        else:
            return (s_lines[len(r_lines)][:80], "(removed)")
    return (s_lines[0][:80], r_lines[0][:80])
