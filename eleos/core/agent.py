"""Evidence-driven optimization agent state machine.

Implements the outer loop (OBSERVE → STRATEGIZE → BRANCH → CONSOLIDATE)
and inner branch loop (INVESTIGATE → EDIT → VERIFY → FIX) with full
tool-use conversation management.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from eleos.core.conversation import Conversation, RUNTIME_CONTEXT_PREFIX, ToolCall
from eleos.core.constraints import normalize_constraints
from eleos.core.branch_progress import BranchProgress, PlanningProgress
from eleos.core.exploration import Exploration, INITIAL_PLAN, PLANNING_PROTOCOL
from eleos.core.benchmark import (
    BenchmarkComparison,
    BenchmarkGate,
    capture_benchmark_environment,
)
from eleos.core.candidates import CandidateArtifact, CandidateStore
from eleos.core.hypotheses import (
    HypothesisLibrary,
    HypothesisRecord,
    blocker_fingerprint,
    blocker_tokens,
    compact_attempt_summary,
    direction_fingerprint,
    direction_scope,
    normalize_blocker_reason,
)
from eleos.core.objective import parse_objective
from eleos.core.prompts import (
    build_branch_message,
    build_fix_message,
    build_flexible_kickoff_message,
    build_flexible_system_prompt,
    build_strategize_message,
    build_system_prompt,
)
from eleos.core.session_artifacts import SessionArtifacts, redact_sensitive_text
from eleos.core.transcript import TranscriptRecorder
from eleos.core.observer import Observer
from eleos.core.source_manager import SourceManager
from eleos.core.tools import (
    ToolExecutor,
    get_tools_for_state,
)
from eleos.core.user_input import UserInputMailbox
from eleos.engine.events import EventBus, EventKind
from eleos.llm import (
    CachedLLMClient,
    ProviderReconnect,
    ProviderRequestProgress,
    ProviderStreamProgress,
)
from eleos.messages import (
    AgentState,
    AcceptedChangeRecord,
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


_LLM_TIMEOUT_STATE_ARTIFACT = "llm-timeout-state.json"
from eleos.verifier.checker import Checker

_NON_CANDIDATE_OUTCOMES = {"diagnosed", "falsified", "blocked"}
_DIAGNOSTIC_DIRECTION = re.compile(r"^Kind:\s*diagnose\b", re.IGNORECASE)
_STRATEGY_HEADER = re.compile(
    r"^[ \t]*(?:\*\*)?(DIRECTIONS|BLOCKED|UNREACHABLE):(?:\*\*)?[ \t]*", re.MULTILINE
)
_CANDIDATE_TOOLS = {"edit_file", "create_file", "run_target"}
_DISCOVERY_TOOLS = frozenset({"read_file", "list_files", "search"})
_WORKING_EVIDENCE_CHARS = 120_000


def _candidate_step_reported_as_blocker(reason: str) -> bool:
    """Recover explicit reports of phase-local tools or an unimplemented candidate."""
    tool = r"\b(?:edit_file|create_file|run_target)\b(?:\(\))?"
    text = " ".join(reason.lower().replace("`", "").split())
    return bool(re.search(
        rf"{tool}\s+(?:(?:is|are|was|were)\s+)?(?:not (?:exposed|available|provided|accessible)|unavailable|hidden)"
        rf"|(?:exposes? neither|does not (?:expose|provide)|no access to)\s+(?:the\s+)?{tool}"
        r"|(?:without first (?:implementing|applying)|must first (?:implement|apply)) "
        r"(?:the |a |this )candidate\b",
        text,
    ))


@dataclass
class BranchResult:
    """Result of a single optimization branch."""

    direction: str
    success: bool
    time_s: float | None = None
    speedup: float | None = None
    description: str = ""
    summary: str = ""
    error: str | None = None
    edits: list[dict] | None = None  # [{path, search, replace}] for re-application
    candidate_id: str | None = None
    unified_diff: str = ""
    artifact: CandidateArtifact | None = None
    hypothesis_id: str | None = None
    outcome: str = "inconclusive"
    blocked_reason: str = ""
    blocker_fingerprint: str = ""
    next_action: str = ""


@dataclass(frozen=True)
class CandidateMeasurement:
    """Fresh reference and candidate evidence for one acceptance decision."""

    comparison: BenchmarkComparison
    reference_result: RunResult
    candidate_result: RunResult
    observations: tuple[dict, ...]


@dataclass
class DirectionWork:
    """Accumulate one strategy and branch interval from its actual events."""

    worker_requests: int = 0
    exact_cache_hits: int = 0
    input_tokens: int = 0
    uncached_input_tokens: int = 0
    output_tokens: int = 0
    responses_without_usage: int = 0
    diagnostic_wall_time_s: float = 0.0
    shell_wall_time_s: float = 0.0
    skipped_steps: int = 0
    run_target_calls: int = 0
    execution_logs: list[str] = field(default_factory=list)
    diagnostics: list[dict] = field(default_factory=list)
    last_failed_target: dict | None = None

    def record_response(self, usage: dict | None, cache_hit: bool) -> None:
        if cache_hit:
            self.exact_cache_hits += 1
        elif usage and "prompt_tokens" in usage and "completion_tokens" in usage:
            cached = usage.get("cached_prompt_tokens", usage.get("cache_read_input_tokens", 0))
            self.input_tokens += usage["prompt_tokens"]
            self.uncached_input_tokens += max(0, usage["prompt_tokens"] - cached)
            self.output_tokens += usage["completion_tokens"]
        else:
            self.responses_without_usage += 1

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def record_tool(self, name: str, result: str) -> None:
        if name not in {"run_target", "run_shell", "run_diagnostic"} or result.startswith("Error:"):
            return
        try:
            data = json.loads(result)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        log = data.get("full_output", {}).get("execution")
        if log:
            self.execution_logs.append(log)
        if name == "run_target" and data.get("verification_passed") is False:
            stderr = " ".join(str(data.get("stderr") or "").split())
            self.last_failed_target = {
                "phase": data.get("failure_phase") or "verification",
                "exit_code": data.get("exit_code"),
                "timed_out": bool(data.get("timed_out")),
                "stderr_tail": redact_sensitive_text(stderr[-600:]),
                "execution_log": log,
            }
        elif name == "run_shell":
            self.shell_wall_time_s += data.get("wall_time_s", 0.0)
        elif name == "run_diagnostic" and "probe" in data:
            self.diagnostics.append(data)
            for step in (data["probe"], *data["steps"]):
                self.diagnostic_wall_time_s += step["wall_time_s"]
                self.skipped_steps += step["status"] == "skipped"
        elif name == "run_diagnostic":
            self.diagnostic_wall_time_s += data.get("wall_time_s", 0.0)

    def summary(self, result: BranchResult) -> dict:
        stats = {key: value for key, value in vars(self).items() if key != "diagnostics"}
        stats["total_tokens"] = self.total_tokens
        measured = result.time_s is not None
        stats["valid_candidates"] = int(measured)
        if measured:
            stats["measurement_status"] = "accepted" if result.success else "measured_and_rejected"
        else:
            stats["measurement_status"] = "no_valid_measurement" if self.run_target_calls else "not_attempted"
        return stats


class _DirectionRejected(Exception):
    """Internal control-flow signal for a user-rejected active branch."""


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


def _bounded_recent_context(
    items: list[str],
    *,
    max_items: int,
    max_chars: int,
) -> str:
    """Render a recent working set while durable artifacts retain full history."""
    if max_items < 1 or max_chars < 500:
        raise ValueError("recent context limits are too small")
    # Reserve room for the omission notice so the advertised character limit is
    # a real upper bound, not a limit plus an uncounted footer.
    content_budget = max_chars - 180
    selected_reversed: list[str] = []
    used = 0
    for item in reversed(items):
        normalized = str(item).strip()
        separator = 2 if selected_reversed else 0
        remaining = content_budget - used - separator
        if len(selected_reversed) >= max_items or remaining < 200:
            break
        if len(normalized) > remaining:
            normalized = normalized[: max(0, remaining - 3)].rstrip() + "..."
        selected_reversed.append(normalized)
        used += separator + len(normalized)
    selected = list(reversed(selected_reversed))
    omitted = len(items) - len(selected)
    prefix = (
        f"({omitted} older item(s) omitted from live context; use the durable "
        "hypothesis tools for relevant history.)\n\n"
        if omitted else ""
    )
    rendered = prefix + "\n\n".join(selected) if selected else "(none yet)"
    return rendered[:max_chars]


class Agent:
    """Agentic optimizer with evidence-driven state and tool-use loops."""

    _LLM_PROGRESS_INTERVAL_S = 15.0
    _STRATEGY_HANDOFF_TOOLS = frozenset({
        "read_file",
        "list_files",
        "search",
        "search_hypotheses",
        "inspect_hypothesis",
        "profile_target",
        "run_diagnostic",
        "run_shell",
    })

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
        flexible_exploration: bool = False,
    ) -> None:
        self._flexible_exploration = bool(flexible_exploration)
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
        self._integration_lessons: list[str] = []
        self._hypothesis_sequence = 0
        self._candidate_sequence = 0
        self._pending_hypothesis_checkpoint: dict | None = None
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
        self._exploration = Exploration() if session_contract is not None else None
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
        self._candidate_store = CandidateStore(self._project_dir)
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
                "flexible_exploration": self._flexible_exploration,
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
                "integration_lessons": list(self._integration_lessons),
                "hypothesis_sequence": self._hypothesis_sequence,
                "exploration": self._exploration.snapshot() if self._exploration else None,
                "candidate_sequence": self._candidate_sequence,
                "pending_hypothesis": self._pending_hypothesis_checkpoint,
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
        if self._exploration and self._exploration.map_dirty:
            self._artifacts.write_json("code-map.json", {
                "overview": self._exploration.overview,
                "entries": [asdict(entry) for entry in self._exploration.code_map],
            })
            self._exploration.map_dirty = False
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
        self._integration_lessons = list(saved.get("integration_lessons", []))
        self._hypothesis_sequence = int(saved.get("hypothesis_sequence", 0))
        tree = saved.get("exploration")
        self._exploration = Exploration.restore(tree) if tree is not None else Exploration(
            legacy_through=self._hypothesis_sequence
        )
        if self._exploration.finished and saved.get("blocked_reason"):
            for node in self._exploration.directions:
                if node.status == "blocked":
                    node.status = "open"
            self._exploration.revision += 1
        self._candidate_sequence = int(saved.get("candidate_sequence", 0))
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
            if _candidate_step_reported_as_blocker(previous_blocker):
                self._trunk.add_user(
                    "The archived session stopped before candidate verification. Select "
                    "the source change in strategy. The execution branch supplies the "
                    f"editing and verification tools. Previous report: {previous_blocker}"
                )
            else:
                self._trunk.add_user(
                    "The archived session was resumed after this previously recorded "
                    f"external blocker: {previous_blocker}. Re-evaluate it from current "
                    "evidence before declaring the session blocked again."
                )
        pending = saved.get("pending_hypothesis")
        if isinstance(pending, dict):
            direction = str(pending.get("direction") or "interrupted hypothesis")
            hypothesis_id = str(pending.get("hypothesis_id") or "")
            interrupted = BranchResult(
                direction=direction,
                success=False,
                description=(
                    "process ended before the hypothesis reached a safe branch "
                    "outcome; its durable transaction was rolled back"
                ),
                hypothesis_id=hypothesis_id or None,
                outcome="inconclusive",
            )
            if hypothesis_id:
                self._finish_hypothesis(hypothesis_id, interrupted)
            self._record_hypothesis_outcome(interrupted)
        self._pending_hypothesis_checkpoint = None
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
        work = getattr(self, "_direction_work", None)
        if work is None:
            return
        if event_type == "llm_request_start":
            work.worker_requests += 1
        elif event_type == "llm_response":
            work.record_response(data["usage"], data["cache_hit"])
        elif event_type == "tool_interaction":
            previous = len(work.diagnostics)
            previous_failure = work.last_failed_target
            work.record_tool(data["name"], data["result"])
            pending = getattr(self, "_pending_hypothesis_checkpoint", None)
            if pending and (
                len(work.diagnostics) > previous or work.last_failed_target is not previous_failure
            ):
                record = self._hypothesis_library.get(pending["hypothesis_id"])
                if record is not None:
                    self._hypothesis_library.save(replace(
                        record,
                        diagnostics=list(work.diagnostics),
                        work={**record.work, "last_failed_target": work.last_failed_target},
                    ))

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

        elif name == "inspect_candidate":
            await self._log(
                f"  Inspect candidate {args.get('candidate_id', '?')}", role="system"
            )

        elif name == "apply_candidate":
            candidate_id = args.get("candidate_id", "?")
            role_name = "system" if result.startswith("OK:") else "error"
            await self._log(f"  Apply candidate {candidate_id}: {result}", role=role_name)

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
        state_name: str,
    ) -> str | None:
        """Run the tool-use loop: LLM responds → execute tools → continue.

        Return the final structured decision when present. Keep intermediate text
        and run_target output for the narrative fallback.
        """
        tools = get_tools_for_state("strategize" if state_name == "explore" else state_name)
        discovery = getattr(self, "_discovery", None)
        measurement = discovery.plan.measurement_plan if discovery is not None else None
        # Do not expose a meaningless profiling action. A model-authored plan may
        # explicitly declare project-specific observation commands for any mode.
        if measurement is None or not measurement.observation_commands:
            tools = [
                tool for tool in tools
                if tool["function"]["name"] != "profile_target"
            ]
        allowed_tools = {tool["function"]["name"] for tool in tools}
        all_content: list[str] = []
        request_sequence = 0
        progress = BranchProgress() if state_name in {"branch", "flexible"} else None
        planning_progress = PlanningProgress() if state_name in {"explore", "strategize"} else None
        post_winning_run_turns = 0
        last_run_improved = False
        verified_regressions = 0

        while True:
            request_sequence += 1

            while True:
                new_context = await self._drain_user_context(conversation, state_name)
                if new_context and progress:
                    progress.reset()
                if new_context and planning_progress:
                    planning_progress.reset()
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
                # Set THINKING state while waiting for LLM
                self._state.state = AgentState.THINKING
                await self._update_state()

                # Call LLM
                branch_status = ""
                trailing_status = ""
                if state_name == "branch":
                    manager = getattr(self, "_source_manager", None)
                    generation = getattr(manager, "discovery_generation", None)
                    if generation is not None:
                        verified = getattr(self._executor, "_last_run_valid", None)
                        status = {True: "passed", False: "failed", None: "unverified"}[verified]
                        branch_status = f"Current source generation {generation}. Current run_target verification: {status}."
                elif state_name == "flexible":
                    trailing_status = self._build_flexible_status_ledger()
                api_messages = conversation.to_api_messages(
                    focused_branch=state_name == "branch",
                    branch_status=branch_status,
                    trailing_status=trailing_status,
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

                # Log request to transcript
                reasoning_effort = getattr(
                    self._config, "reasoning_effort", None
                )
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

            # Log response to transcript
            usage_data = None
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

            # Record assistant message
            content = response.content or None
            conversation.add_assistant(content=content, tool_calls=tool_calls or None)

            # Accumulate content
            if content:
                all_content.append(content)
                await self._events.emit(
                    EventKind.CONTEXT,
                    {"prompt": "(tool loop request)", "response": content},
                )
                # Log LLM reasoning when it comes with tool calls
                if tool_calls:
                    # Show brief reasoning before the tool calls
                    brief = content.strip().split("\n")[0][:120]
                    await self._log(f"  💭 {brief}", role="agent")

            # If no tool calls, LLM is done — log its final reasoning
            if not tool_calls:
                if state_name in {"explore", "flexible"}:
                    if content and state_name == "flexible":
                        await self._log(f"  💭 {content[:500]}", role="agent")
                    self._log_transcript("llm_request_end", {
                        "actor": "harness", "request_id": request_id, "outcome": "complete",
                    })
                    return content
                if state_name == "strategize":
                    decision = self._strategy_result(content or "")
                    if (
                        decision and decision[0] != "DIRECTIONS"
                        and _candidate_step_reported_as_blocker(decision[1])
                    ):
                        correction = (
                            "Candidate editing and run_target are available in the execution "
                            "branch. Return DIRECTIONS with the candidate change to verify."
                        )
                    elif decision:
                        self._log_transcript("llm_request_end", {
                            "actor": "harness", "request_id": request_id, "outcome": "complete",
                        })
                        return content
                    else:
                        correction = (
                            "Your strategic response did not contain a parseable single "
                            "DIRECTIONS:, UNREACHABLE:, or BLOCKED: result. Give one "
                            "numbered direction or a concrete reason for ending the session."
                        )
                    conversation.add_user(correction)
                    self._log_transcript("llm_request_end", {
                        "actor": "harness",
                        "request_id": request_id,
                        "outcome": "continued_without_required_block",
                    })
                    continue

                branch_result = (
                    self._parse_branch_result(content, "")
                    if state_name == "branch" and content and "RESULT:" in content
                    else None
                )
                if branch_result and (
                    branch_result.outcome == "needs_candidate"
                    or (
                        branch_result.outcome == "blocked"
                        and _candidate_step_reported_as_blocker(branch_result.description)
                    )
                ):
                    self._promote_candidate_direction()
                    conversation.add_user(
                        "Continue this transaction with the proposed candidate. Use edit_file "
                        "or create_file for the implementation and run_target for formal "
                        "verification. Keep only edits intended for the production candidate."
                    )
                    self._log_transcript("llm_request_end", {
                        "actor": "harness", "request_id": request_id, "outcome": "continued_for_candidate",
                    })
                    continue
                if (
                    state_name in {"branch", "consolidate"}
                    and not self._executor._run_target_called
                    and (
                        state_name == "consolidate"
                        or self._source_manager.has_branch_changes()
                    )
                    and not (
                        branch_result is not None
                        and branch_result.outcome in _NON_CANDIDATE_OUTCOMES
                        and branch_result.description != "no result reported"
                        and branch_result.description
                    )
                ):
                    conversation.add_user(
                        "You haven't called run_target() yet. You MUST call run_target() "
                        "to verify your changes, then provide a RESULT block. Continue."
                    )
                    self._log_transcript("llm_request_end", {
                        "actor": "harness",
                        "request_id": request_id,
                        "outcome": "continued_without_tool",
                    })
                    continue

                if (
                    state_name == "consolidate"
                    and "LESSONS:" not in (response.content or "")
                ):
                    conversation.add_user(
                        "Your consolidation response omitted the required LESSONS: "
                        "block. Summarize only evidence-backed integration lessons "
                        "and their consequence for the next strategy step."
                    )
                    self._log_transcript("llm_request_end", {
                        "actor": "harness",
                        "request_id": request_id,
                        "outcome": "continued_without_lessons",
                    })
                    continue

                if content:
                    await self._log(f"  💭 {content[:500]}", role="agent")
                self._log_transcript("llm_request_end", {
                    "actor": "harness",
                    "request_id": request_id,
                    "outcome": "complete",
                })
                if branch_result is not None:
                    return content
                return "\n\n".join(all_content) if all_content else None

            # Execute each tool call
            self._state.state = AgentState.OPTIMIZING
            await self._update_state()

            for tc in tool_calls:
                if tc.name not in allowed_tools:
                    result = (
                        f"Error: [tool_unavailable_in_phase] {tc.name} is unavailable in {state_name}."
                    )
                    if state_name == "strategize" and tc.name in _CANDIDATE_TOOLS:
                        result += " Return DIRECTIONS for a candidate branch to edit and call run_target."
                else:
                    if tc.name == "run_target":
                        work = getattr(self, "_direction_work", None)
                        if work is not None:
                            work.run_target_calls += 1
                        if state_name == "branch":
                            self._promote_candidate_direction()
                    if tc.name == "recall_tool_result":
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

                # Structured logging by tool type
                await self._log_tool_call(
                    tc, result, initiated_by="llm", request_id=request_id
                )
                if progress:
                    if tc.name == "revert_edits":
                        progress.reset()
                    else:
                        progress.observe(tc.name, tc.arguments, result)
                if state_name == "flexible" and tc.name == "revert_edits":
                    self._record_flexible_revert_result(result)
                if planning_progress:
                    planning_progress.observe(tc.name, tc.arguments, result)

                # Include run_target results in collected content for downstream parsing
                if tc.name == "run_target":
                    all_content.append(f"[run_target output]: {result}")

            if (
                state_name == "flexible"
                and any(tc.name == "run_target" for tc in tool_calls)
            ):
                if await self._handle_flexible_run_target(conversation):
                    self._log_transcript("llm_request_end", {
                        "actor": "harness",
                        "request_id": request_id,
                        "outcome": "repair_completed",
                    })
                    return "REPAIR_COMPLETED"
            elif (
                state_name in {"branch", "consolidate"}
                and any(tc.name == "run_target" for tc in tool_calls)
                and self._executor._run_target_called
                and self._executor._last_run_valid is not True
            ):
                post_winning_run_turns = 0
                last_run_improved = False
                conversation.add_user(build_fix_message(
                    error_details=(
                        "The harness rejected the last run: verification_passed=false. "
                        "Its timing is invalid and must not be cited as an improvement."
                    ),
                ))
            elif (
                state_name == "branch"
                and any(tc.name == "run_target" for tc in tool_calls)
                and self._executor._run_target_called
                and self._executor._last_run_valid is True
            ):
                post_winning_run_turns = 0
                last_result = getattr(self._executor, "_last_run_result", None)
                candidate_time = getattr(last_result, "wall_time_s", None)
                best_time = getattr(self._state, "best_time_s", 0.0)
                improved = self._is_repair() or (
                    isinstance(candidate_time, (int, float))
                    and (best_time <= 0 or candidate_time < best_time)
                )
                last_run_improved = bool(improved)
                if improved:
                    verified_regressions = 0
                    timing_note = (
                        f" ({candidate_time:.4f}s vs best {best_time:.4f}s)"
                        if isinstance(candidate_time, (int, float)) and best_time > 0
                        else ""
                    )
                    conversation.add_user(
                        f"run_target passed all contract checks and improved the metric{timing_note}. "
                        "Do not spend extra turns on post-hoc captures, disassembly, or redundant audits. "
                        "Return RESULT now with status: verified so the harness can consolidate this win and advance."
                    )
                else:
                    verified_regressions += 1
                    timing_note = (
                        f"{candidate_time:.4f}s vs best {best_time:.4f}s"
                        if isinstance(candidate_time, (int, float)) and best_time > 0
                        else "no improvement over best"
                    )
                    if verified_regressions == 1:
                        conversation.add_user(
                            f"run_target passed correctness checks but did NOT improve the metric ({timing_note}). "
                            "Do NOT throw away your working edits immediately if a concrete bottleneck caused the regression: "
                            "run a quick diagnostic or structural check via run_shell (for example checking hot state/frame size, "
                            "stage/dispatch counts, register spill, or per-stage timings) to identify WHY it was slower. "
                            "If a targeted in-place fix (especially removing redundant work/state or completing a coupled cleanup) "
                            "can turn this into a clear win, edit, verify with a fast proxy check, and re-run run_target. "
                            "Only if the core mechanism itself is disproven, return RESULT with status: falsified and the exact cause."
                        )
                    else:
                        conversation.add_user(
                            f"This refined run_target still passed correctness without beating best ({timing_note}). "
                            "Unless a concrete new structural fix predicts a materially faster result, return RESULT now "
                            "with status: falsified and the exact measured findings so the planner can pivot cleanly."
                        )
            elif state_name == "branch":
                if any(tc.name in {"edit_file", "create_file"} for tc in tool_calls):
                    post_winning_run_turns = 0
                    last_run_improved = False
                elif (
                    last_run_improved
                    and self._executor._run_target_called
                    and self._executor._last_run_valid is True
                    and not any(tc.name == "run_target" for tc in tool_calls)
                ):
                    post_winning_run_turns += 1
                    if post_winning_run_turns == 3:
                        conversation.add_user(
                            "A winning verified run_target result is already recorded with no subsequent edits. "
                            "Stop post-hoc inspection and return RESULT now with status: verified."
                        )
                    elif post_winning_run_turns >= 5:
                        self._log_transcript("branch_progress", {
                            "action": "yield",
                            "reason": "Submitted existing winning verified run_target result after extended post-verification inspection.",
                            "request_id": request_id,
                        })
                        return (
                            "RESULT:\nstatus: verified\ndescription: Existing winning verified run_target result "
                            "submitted after post-verification inspection."
                        )

            self._log_transcript("llm_request_end", {
                "actor": "harness",
                "request_id": request_id,
                "outcome": "tools_executed",
                "tool_count": len(tool_calls),
            })
            review = progress.review() if progress else None
            if review:
                action, reason = review
                self._log_transcript("branch_progress", {"action": action, "reason": reason, "request_id": request_id})
                await self._log(f"Branch progress ({action}): {reason}", role="agent")
                if state_name == "flexible":
                    conversation.add_user(
                        f"{reason} Stop re-reading files you already inspected — make a concrete "
                        "edit, run a quick check via run_shell, call run_target() to verify, call "
                        "revert_edits() to pivot cleanly, or finish if no high-leverage bottleneck remains."
                    )
                    progress.reset()
                elif action == "warn":
                    conversation.add_user(
                        f"{reason} Stop re-reading files you already inspected — apply your candidate "
                        "edit with edit_file and call run_target, run a distinct diagnostic probe, or "
                        "return RESULT with the missing evidence so the planner can select another approach."
                    )
                else:
                    if self._executor._last_run_valid is True:
                        return f"RESULT:\nstatus: verified\ndescription: Existing run_target result submitted for verification. {reason}"
                    tree = getattr(self, "_exploration", None)
                    if tree and tree.current_experiment:
                        tree.current_experiment.stalled = True
                    return (f"RESULT:\nstatus: inconclusive\ndescription: Repeated observations after a progress warning. {reason}"
                            "\nnext_action: Choose a different probe or changed control within this direction.")
            planning_nudge = planning_progress.review() if planning_progress else None
            if planning_nudge:
                self._log_transcript("planning_progress", {"action": "nudge", "reason": planning_nudge, "request_id": request_id})
                await self._log(f"Planning progress (nudge): {planning_nudge}", role="agent")
                conversation.add_user(
                    f"{planning_nudge} Planning mode is read-only and cannot edit or run benchmarks. "
                    "Stop re-reading the same files and return one valid planning action now so the "
                    "execution branch can inspect remaining line details, implement, and measure it."
                )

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

    # --- State: STRATEGIZE ---

    async def _strategize(self) -> str | None:
        """Investigate until one evidence-backed next hypothesis is selected."""
        self._state.state = AgentState.OPTIMIZING
        await self._update_state()
        await self._log("\n--- Strategizing ---", role="agent")

        # The full inventory is an initial navigation aid. Later strategy turns keep
        # dynamically tracked sources and the prior evidence handoff; compact contract
        # provenance supplies declared build inputs without duplicating them here.
        tracked_files = tuple(sorted(self._source_manager.get_tracked_files()))
        initial_inventory = (
            self._discovery.inventory[:80]
            if not self._hypothesis_history else ()
        )
        visible_files = list(dict.fromkeys((
            *tracked_files,
            *initial_inventory,
        )))
        file_listing = "\n".join(visible_files) or "(expand relevant paths with tools)"
        all_ledger = self._hypothesis_library.session_ledger(
            self._artifacts.session_id,
            limit=None,
        )
        recent_evidence = []
        latest_failure = next(
            (item for item in reversed(all_ledger) if item.get("last_failed_target")),
            None,
        )
        for item in all_ledger[-6:]:
            evidence = {
                key: item[key] for key in ("blocked_reason", "next_action", "diagnostic")
                if item.get(key)
            }
            if evidence:
                recent_evidence.append(f"- #{item['sequence']} " + json.dumps(evidence, ensure_ascii=False))
        if latest_failure:
            recent_evidence.append(
                f"- Latest failed run_target (#{latest_failure['sequence']}) "
                + json.dumps(latest_failure["last_failed_target"], ensure_ascii=False)
            )
        attempt_summaries = "\n".join(
            (
                f"- #{item['sequence']} [{item['status']}]"
                + (
                    f" {item['candidate_time_s']:.4f}s"
                    if item["candidate_time_s"] is not None else ""
                )
                + f": {item['summary']}"
            )
            for item in all_ledger
        ) or "(none yet)"

        # Build strategize message
        message = build_strategize_message(
            target=self._target,
            workload=self._workload,
            objective=self._objective,
            baseline_time=self._state.baseline_time_s,
            best_time=self._state.best_time_s,
            speedup=self._state.baseline_time_s / self._state.best_time_s if self._state.best_time_s > 0 else 1.0,
            gap=self._gap_description(),
            profile=self._format_profile_json(),
            file_listing=file_listing,
            project_context=self._discovery.to_strategy_prompt(),
            attempt_summaries=attempt_summaries,
            hypothesis_ledger="\n".join(recent_evidence) or "(none yet)",
            consolidation_lessons=(
                _bounded_recent_context(
                    self._integration_lessons,
                    max_items=6,
                    max_chars=6_000,
                )
            ),
            session_goal="repair" if self._is_repair() else "optimize",
            failure_evidence=getattr(
                self, "_repair_baseline_diagnostic", "(not available)"
            ),
        )
        tree = getattr(self, "_exploration", None)
        context = ""
        if tree is not None:
            legacy_statuses = {item["sequence"]: item["status"] for item in all_ledger
                               if item["sequence"] <= tree.legacy_through}
            if tree.directions:
                self._trunk.compact_with_tool_evidence(
                    "Continue from the current accepted baseline.", tool_names=self._STRATEGY_HANDOFF_TOOLS,
                    max_evidence_chars=_WORKING_EVIDENCE_CHARS,
                )
            baseline_log = getattr(self, "_baseline_execution_log_path", None)
            background = (
                f"Objective: {self._objective}\n{self._gap_description()}\n"
                f"{self._discovery.to_strategy_prompt()}\nProject files:\n{file_listing}\n"
                f"Observations: {self._format_profile_json()}\n"
                + (f"Baseline execution log: {baseline_log}\n" if baseline_log else "")
                + f"Baseline evidence: {getattr(self, '_repair_baseline_diagnostic', '')}\n"
                f"Complete experiment index:\n{attempt_summaries}\n"
                f"Recent evidence:\n{chr(10).join(recent_evidence)}\n"
                f"Integration lessons:\n{chr(10).join(self._integration_lessons[-6:])[:6000]}"
            )
            while not tree.finished:
                if self._session_finish_event.is_set():
                    raise _SessionFinishRequested()
                architecture = tree.map_context(self._project_dir)
                if len(architecture) > 12_000:
                    map_path = (self._artifacts.session_dir / "code-map.json").relative_to(self._project_dir)
                    architecture = (architecture[:12_000].rsplit("\n", 1)[0] +
                                    f"\nMore source anchors: search or page {map_path.as_posix()}. Check file revisions before reuse.")
                self._trunk.add_user(
                    f"{background}\n\nCode map (accepted source baseline):\n{architecture}\n\n"
                    f"Exploration tree:\n{tree.context()}\n"
                    + (PLANNING_PROTOCOL.replace("<direction>", tree.current.id) if tree.current else INITIAL_PLAN)
                )
                planning_start = len(self._trunk.messages)
                while True:
                    response = await self._tool_loop(self._trunk, "explore")
                    if not tree.directions:
                        decision = self._strategy_result(response or "")
                        if decision and decision[0] == "BLOCKED" and not _candidate_step_reported_as_blocker(decision[1]):
                            self._blocked_reason = decision[1]
                            self._save_checkpoint()
                            return None
                    try:
                        trial = tree.apply(response or "", self._project_dir,
                                           self._hypothesis_sequence + 1, self._state.accepted_changes,
                                           goal=self._session_goal.value,
                                           reads=self._trunk.observed_read_paths(planning_start),
                                           legacy_statuses=legacy_statuses)
                        break
                    except (ValueError, OSError) as error:
                        self._trunk.add_user(f"Planning decision rejected: {error}. Correct the action.")
                if trial is not None:
                    direction = trial.instruction
                    current = tree.current
                    shared_evidence = "\n".join(f"#{n}: {finding}" for n, finding in list(current.findings.items())[-3:])
                    context = (f"\n\nDirection {current.id}: {current.question}\n"
                               f"{current.prediction}\n{shared_evidence}\n{trial.reason}\n"
                               f"Method session {current.method.id}: {current.method.title}\n"
                               f"{tree.method_context()}\n\nShared code map (accepted baseline):\n{architecture}")
                    break
                self._trunk.compact_with_tool_evidence(
                    "Continue from the recorded exploration tree.", tool_names=self._STRATEGY_HANDOFF_TOOLS,
                    max_evidence_chars=_WORKING_EVIDENCE_CHARS,
                )
                self._save_checkpoint()
                await self._log(f"Exploration updated: {tree.context()[:320]}", role="agent")
            else:
                blockers = [d for d in tree.directions if d.status == "blocked"]
                if blockers:
                    self._blocked_reason = "\n".join(f"{d.id}: {d.conclusion}" for d in blockers)
                    self._save_checkpoint()
                return None
        else:
            self._trunk.add_user(message)
            response = await self._tool_loop(self._trunk, "strategize")
            decision = self._strategy_result(response or "")
            if decision is None:
                await self._log("No valid direction was parsed. Response tail:", role="error")
                await self._log((response or "")[-500:], role="error")
                return None
            kind, direction = decision
            if kind != "DIRECTIONS":
                await self._log(f"\n{kind}: {direction}", role="agent")
                self._blocked_reason = direction
                return None
        await self._log(f"Selected direction for branch verification: {direction}", role="agent")

        handoff = (
            "## Harness-Selected Active Hypothesis\n\n"
            "This is the direction selected for the active branch. Continue it until "
            f"it is verified, falsified, or blocked:\n{direction}{context}"
        )
        prior_refs = dict.fromkeys(re.findall(r"(?<![\w-])(?:#|[hH])([0-9]{1,9})\b", direction))
        for sequence in list(prior_refs)[:3]:
            record = self._hypothesis_library.get(f"{self._artifacts.session_id}-h{int(sequence):04d}")
            if record is not None and record.session_id == self._artifacts.session_id:
                handoff += "\n\n" + self._hypothesis_library.branch_reference(record)
        repeated = self._repeated_blocker_for_direction(direction)
        if repeated is not None and not self._declares_new_blocker_evidence(direction):
            handoff += (
                f"\n\nRelated direction {repeated.hypothesis_id} reported: "
                f"{repeated.blocked_reason or repeated.description}. "
                "If this candidate depends on the same prerequisite, check for a "
                "changed condition before repeating the experiment."
            )

        carry_line = re.search(r"(?mi)^Carry:[ \t]*([^\r\n]*)", response or "")
        carry_refs = set(re.findall(r"\bE-[0-9a-f]{12}\b", carry_line[1])) if carry_line else set()
        handoff_stats = self._trunk.compact_with_tool_evidence(
            handoff,
            tool_names=self._STRATEGY_HANDOFF_TOOLS,
            max_evidence_chars=_WORKING_EVIDENCE_CHARS,
            carry_refs=carry_refs,
        )
        self._log_transcript("context_handoff", {
            "actor": "harness",
            "from_state": "strategize",
            "to_state": "branch",
            "source_generation": self._source_manager.discovery_generation,
            **handoff_stats,
        })

        return direction

    # --- State: BRANCH ---

    def _promote_candidate_direction(self) -> None:
        original = getattr(self, "_active_direction", None) or ""
        if self._is_repair() or not _DIAGNOSTIC_DIRECTION.match(original):
            return
        direction = _DIAGNOSTIC_DIRECTION.sub("Kind: optimize", original, count=1)
        self._active_direction = direction
        pending = getattr(self, "_pending_hypothesis_checkpoint", None)
        hypothesis_id = pending["hypothesis_id"] if pending else None
        tree = getattr(self, "_exploration", None)
        if tree and tree.current_experiment:
            tree.current_experiment.kind = "optimize"
        if hypothesis_id:
            record = self._hypothesis_library.get(hypothesis_id)
            if record is not None:
                self._hypothesis_library.save(replace(
                    record, direction=direction, scope=direction_scope(direction),
                    direction_fingerprint=direction_fingerprint(direction),
                ))
        self._log_transcript("direction_promoted", {
            "actor": "harness", "hypothesis_id": hypothesis_id,
            "original_direction": original, "direction": direction,
        })

    def _retain_branch_discovery(self, conversation: Conversation, start: int) -> None:
        calls = [
            call for message in conversation.messages[start:]
            for call in message.tool_calls or ()
        ]
        if not calls or any(call.name not in _DISCOVERY_TOOLS and call.name != "recall_tool_result" for call in calls):
            return
        if self._source_manager.has_branch_changes():
            return
        stats = conversation.compact_with_tool_evidence(
            "Use the retained read-only investigation to choose the next action.",
            tool_names=_DISCOVERY_TOOLS,
            max_evidence_chars=_WORKING_EVIDENCE_CHARS,
        )
        self._trunk = conversation
        self._log_transcript("context_handoff", {
            "actor": "harness",
            "from_state": "branch",
            "to_state": "strategize",
            "source_generation": self._source_manager.discovery_generation,
            **stats,
        })

    async def _run_branch(
        self, direction: str, hypothesis_sequence: int
    ) -> BranchResult:
        """Execute a single optimization branch.

        No internal state machine — LLM has full freedom to investigate, edit,
        run, fix as it sees fit. We just provide tools and a conversation fork.

        File management: SourceManager auto-backs up files on first edit.
        After branch completes, we restore all modified files to their pre-branch state.
        If branch succeeds, we record the diffs for later consolidation.
        """
        self._ensure_control_state()
        await self._log(f"\n--- Testing hypothesis ---\n{direction[:240]}", role="agent")
        self._active_direction = direction
        self._direction_rejection_reason = ""
        self._direction_reject_event.clear()
        self._source_manager.begin_branch(f"hypothesis_{hypothesis_sequence}")
        self._measurement_context = f"hypothesis {hypothesis_sequence}"
        branch_result: BranchResult | None = None
        try:
            try:
                branch_result = await self._run_active_branch(
                    direction, hypothesis_sequence
                )
            except _SessionFinishRequested:
                reason = self._session_finish_reason
                description = "session finish requested by user"
                if reason:
                    description += f": {reason}"
                await self._log(
                    "  Finish requested; current direction rolled back."
                    + (f" Reason: {reason}" if reason else ""),
                    role="agent",
                )
                branch_result = BranchResult(
                    direction=self._active_direction,
                    success=False,
                    description=description,
                    outcome="stopped_by_user",
                )
            except _DirectionRejected:
                reason = self._direction_rejection_reason
                description = "direction rejected by user"
                if reason:
                    description += f": {reason}"
                self._log_transcript("user_intervention", {
                    "actor": "user",
                    "action": "reject_direction",
                    "direction": self._active_direction,
                    "reason": reason,
                    "hypothesis_sequence": hypothesis_sequence,
                })
                await self._log(
                    "  Direction rejected by user; branch rolled back."
                    + (f" Reason: {reason}" if reason else ""),
                    role="agent",
                )
                branch_result = BranchResult(
                    direction=self._active_direction,
                    success=False,
                    description=description,
                    outcome="rejected_by_user",
                )
            return branch_result
        finally:
            provenance = self._source_manager.branch_provenance()
            artifacts = getattr(self, "_artifacts", None)
            if provenance and artifacts is not None:
                provenance.update({
                    "hypothesis_sequence": hypothesis_sequence,
                    "direction": self._active_direction,
                    "outcome": (
                        branch_result.outcome if branch_result is not None
                        else "interrupted"
                    ),
                    "description": (
                        branch_result.description if branch_result is not None else ""
                    ),
                    "candidate_id": (
                        branch_result.candidate_id if branch_result is not None else None
                    ),
                })
                artifacts.append_jsonl(
                    "branch-provenance.jsonl", provenance
                )
            self._source_manager.end_branch()
            self._active_direction = None
            self._direction_rejection_reason = ""
            self._direction_reject_event.clear()

    async def _run_active_branch(
        self, direction: str, hypothesis_sequence: int
    ) -> BranchResult:
        """Run a branch while the caller owns its rollback transaction."""

        # Fork conversation — LLM gets full trunk history + direction instruction
        branch_msg = build_branch_message(
            direction=None,
            session_goal="repair" if self._is_repair() else "optimize",
            failure_evidence=getattr(
                self, "_repair_baseline_diagnostic", "(not available)"
            ),
        )
        branch_conv = self._trunk.fork(branch_msg)
        branch_start = len(branch_conv.messages)

        # Let LLM do its thing — pure tool loop, no state constraints
        self._state.state = AgentState.OPTIMIZING
        await self._update_state()

        # Track whether run_target was called during this branch
        self._executor._run_target_called = False
        self._executor._last_run_valid = None
        self._executor._last_run_result = None
        self._measurement_failure_description = None

        try:
            response = await self._tool_loop(branch_conv, "branch")
        finally:
            self._retain_branch_discovery(branch_conv, branch_start)
        direction = getattr(self, "_active_direction", None) or direction
        result = self._parse_branch_result(response or "", direction)
        work = getattr(self, "_direction_work", None)
        if result.outcome == "diagnosed" and work and work.diagnostics:
            latest = work.diagnostics[-1]
            failed = next((
                step for step in (latest["probe"], *latest["steps"])
                if step["status"] == "failed"
            ), None)
            if failed:
                result.outcome = "inconclusive"
                reason = f"{failed['label']}: {', '.join(failed['failures'])}"
                result.description = f"Diagnostic evidence incomplete: {reason}. {result.description}"
                result.next_action = ""
        # A read-only investigation can disprove its own premise. With no net source
        # change there is no candidate to verify, and expensive measurement would
        # only remeasure baseline noise.
        if not self._source_manager.has_branch_changes():
            result.success = False
            result.time_s = None
            if not result.description:
                result.description = "direction ruled out without source changes"
            if result.outcome not in _NON_CANDIDATE_OUTCOMES:
                result.outcome = "inconclusive"
            if result.outcome == "diagnosed":
                await self._log(
                    f"  Diagnostic completed: {result.description}",
                    role="agent",
                )
            else:
                await self._log(
                    f"  ○ Ruled out without build: {result.description}",
                    role="agent",
                )
            return result

        run_valid = self._executor._last_run_valid is True
        if run_valid and result.outcome in _NON_CANDIDATE_OUTCOMES:
            result.success = False
            result.time_s = None
            await self._log(f"  Branch closed: {result.description}", role="agent")
            return result

        measurement: CandidateMeasurement | None = None
        repair_candidate = (
            self._executor._last_run_result
            if (
                self._is_repair()
                and self._executor._last_run_valid is True
            )
            else None
        )
        if (
            not self._is_repair()
            and self._executor._last_run_valid is True
        ):
            measurement = await self._await_rejectable(
                self._measure_candidate_against_reference(
                    f"hypothesis {hypothesis_sequence}"
                )
            )

        # Parse narrative fields, then replace success/timing with mechanical evidence.
        if self._is_repair() and repair_candidate is not None:
            result.success = True
            result.outcome = "accepted"
            result.time_s = repair_candidate.wall_time_s
            result.description = (
                f"{result.description}; " if result.description else ""
            ) + "reproducer exited successfully and all correctness checks passed"
        elif measurement is None:
            result.success = False
            result.time_s = None
            if result.outcome not in _NON_CANDIDATE_OUTCOMES:
                result.outcome = "inconclusive"
            if (
                result.outcome == "diagnosed"
                and not self._executor._run_target_called
            ):
                rollback_note = (
                    "diagnostic instrumentation was transactionally rolled back"
                )
                result.description = (
                    f"{result.description}; {rollback_note}"
                    if result.description else rollback_note
                )
            else:
                mechanical_description = self._mechanical_failure_description()
                result.description = (
                    f"{result.description}; {mechanical_description}"
                    if (
                        result.description
                        and result.description != "no result reported"
                    )
                    else mechanical_description
                )
        else:
            comparison = measurement.comparison
            result.success = comparison.accepted
            result.outcome = "accepted" if comparison.accepted else "falsified"
            result.time_s = comparison.candidate_median_s
            evidence = (
                f"{comparison.relative_improvement * 100:.2f}% improvement; "
                f"{comparison.reason}"
            )
            result.description = (
                f"{result.description}; {evidence}" if result.description else evidence
            )

        # If successful, record the edits made
        if result.success and result.time_s is not None:
            result.speedup = (
                self._state.baseline_time_s / result.time_s
                if (
                    not self._is_repair()
                    and result.time_s > 0
                )
                else 1.0
            )
            # Save the edits (diff from original) for consolidation
            result.edits = self._source_manager.get_branch_edits()
            result.unified_diff = self._source_manager.get_branch_diff()
            self._candidate_sequence = getattr(self, "_candidate_sequence", 0) + 1
            result.candidate_id = f"candidate-{self._candidate_sequence:04d}"
            result.artifact = CandidateArtifact(
                candidate_id=result.candidate_id,
                sequence=self._candidate_sequence,
                direction=direction,
                description=result.description,
                time_s=result.time_s,
                speedup=result.speedup,
                edits=tuple(copy.deepcopy(result.edits)),
                unified_diff=result.unified_diff,
                reference_samples=tuple(
                    self._timing_samples(measurement.reference_result)
                    if measurement is not None else ()
                ),
                candidate_samples=tuple(
                    self._timing_samples(measurement.candidate_result)
                    if measurement is not None
                    else self._timing_samples(repair_candidate)
                ),
                benchmark_observations=tuple(
                    copy.deepcopy(measurement.observations)
                    if measurement is not None else ()
                ),
            )
            artifact_path = self._candidate_store.save(result.artifact)
            await self._log(
                f"  ✓ {result.time_s:.4f}s ({result.speedup:.2f}x); "
                f"saved {artifact_path.relative_to(self._project_dir)}",
                role="agent",
            )
        elif result.outcome == "diagnosed":
            await self._log(
                f"  Diagnostic completed: {result.description}",
                role="agent",
            )
        elif not result.success:
            await self._log(f"  ✗ Failed: {result.description}", role="agent")

        return result

    def _mechanical_failure_description(self) -> str:
        """Keep exact bounded failure evidence in the cross-branch ledger."""
        measurement_failure = getattr(
            self,
            "_measurement_failure_description",
            None,
        )
        if measurement_failure:
            return measurement_failure
        if not self._executor._run_target_called:
            return "branch ended with unverified source changes"
        run = self._executor._last_run_result
        if run is None:
            return "mechanical verification failed without a captured run result"
        details = [
            "mechanical verification failed",
            f"phase={run.failure_phase or 'unknown'}",
            f"exit={run.exit_code}",
            f"timed_out={str(run.timed_out).lower()}",
        ]
        stderr = " ".join(run.stderr.strip().split())
        if stderr:
            details.append(f"stderr_tail={stderr[-600:]}")
        return "; ".join(details)

    # --- State: CONSOLIDATE ---

    async def _consolidate(self, result: BranchResult) -> bool:
        """Run consolidation with unconditional transaction cleanup."""
        try:
            return await self._run_consolidation_transaction(result)
        finally:
            self._source_manager.end_branch()

    def _compact_after_consolidation(
        self,
        candidate_summary: str,
        *,
        disposition: str,
        preserve_source_evidence: bool,
    ) -> None:
        """Create a transaction-consistent handoff to the next strategy phase."""
        hypothesis_history = getattr(self, "_hypothesis_history", [])
        hypothesis_evidence = (
            hypothesis_history[-1]
            if hypothesis_history
            else f"Candidate result:\n{candidate_summary}"
        )
        consolidation_lessons = getattr(self, "_integration_lessons", [])
        lesson_evidence = (
            consolidation_lessons[-1]
            if consolidation_lessons
            else "No model-authored integration lessons were accepted."
        )
        summary = (
            "## Harness-Recorded Candidate Outcome\n\n"
            f"{candidate_summary}\n\n"
            f"Disposition: {disposition}\n\n"
            f"{hypothesis_evidence}\n\n{lesson_evidence}"
        )
        if preserve_source_evidence:
            # Consolidation ran against a temporary candidate tree. Once rollback
            # restores the pre-candidate tree, only the evidence retained before that
            # transaction is authoritative current-source evidence.
            stats = self._trunk.compact_with_tool_evidence(
                summary,
                tool_names=frozenset(),
            )
        else:
            # A committed candidate changes the source baseline. Previous exact reads
            # may now be stale, so keep outcome memory but require focused fresh reads.
            prior_count = len(self._trunk.retained_tool_evidence())
            self._trunk.compact(
                summary
                + "\n\nThe source baseline changed. Prior exact source observations "
                "were invalidated; re-read only affected details needed by the next "
                "hypothesis."
            )
            stats = {
                "prior_interactions": prior_count,
                "available_interactions": 0,
                "retained_interactions": 0,
                "duplicate_interactions": 0,
                "dropped_interactions": prior_count,
                "evidence_chars": 0,
            }
        if hasattr(self, "_transcript"):
            self._log_transcript("context_handoff", {
                "actor": "harness",
                "from_state": "consolidate",
                "to_state": "strategize",
                "source_generation": self._source_manager.discovery_generation,
                "source_evidence_preserved": preserve_source_evidence,
                "disposition": disposition,
                **stats,
            })

    async def _run_consolidation_transaction(
        self, result: BranchResult
    ) -> bool:
        """Mechanically replay and integrate one verified candidate.

        The LLM can inspect and mechanically apply the complete tested candidate,
        runs verification, and reports the outcome.
        Returns True to continue optimizing, False to stop.
        """
        self._state.state = AgentState.VERIFYING
        await self._update_state()
        await self._log("\n--- Consolidating ---", role="agent")

        # Reset run_target tracking for consolidation phase
        self._measurement_context = "consolidated candidate"
        self._executor._run_target_called = False
        self._executor._last_run_valid = None
        self._executor._last_run_result = None
        self._source_manager.begin_branch(
            f"integrate_{result.candidate_id or 'candidate'}"
        )
        self._executor.register_candidates(
            [result.artifact] if result.artifact is not None else []
        )

        speedup_str = f"{result.speedup:.2f}x" if result.speedup else "?"
        candidate_summary = (
            f"  Candidate: {result.candidate_id}\n"
            f"  Verified time: {result.time_s:.4f}s; effect: {speedup_str}\n"
            f"  Description: {result.description}\n"
            f"  Use inspect_candidate({result.candidate_id!r}) for the full diff "
            f"and apply_candidate({result.candidate_id!r}) for exact replay."
        )

        # Build consolidation prompt — LLM gets full tools to integrate
        consolidate_msg = (
            (
                "## Verified Repair Candidate Integration\n\n"
                f"{candidate_summary}\n\n"
                "Replay the verified repair candidate, then call "
                "run_target(). Do not change the reproducer, normalize an error "
                "exit, suppress the failure, weaken assertions, or introduce a new "
                "repair hypothesis. Return LESSONS and OBJECTIVE_MET only when "
                "verification_passed=true."
            )
            if self._is_repair() else
            "## Verified Candidate Integration\n\n"
            f"{candidate_summary}\n\n"
            f"### Current State\n"
            f"- Baseline: {self._state.baseline_time_s:.4f}s\n"
            f"- Current best: {self._state.best_time_s:.4f}s\n"
            f"- Objective: {self._objective}\n"
            f"- Gap: {self._gap_description()}\n\n"
            f"### Your Task\n"
            f"Integrate the successful optimizations into the codebase:\n"
            f"1. Inspect the candidate with inspect_candidate(candidate_id)\n"
            f"2. Replay it with apply_candidate(candidate_id); a conflict fails atomically\n"
            f"3. Run run_target() after the complete integrated change set\n"
            f"4. Do not introduce a new optimization direction during integration\n\n"
            f"After verification, report:\n"
            f"- FINAL_TIME: <seconds>\n"
            f"- LESSONS: <concise evidence-backed integration lessons>\n"
            f"- Then say OBJECTIVE_MET if target reached"
        )
        self._trunk.add_user(consolidate_msg)

        # Consolidation has candidate tools in addition to normal branch tools.
        try:
            response = await self._tool_loop(self._trunk, "consolidate")
        except BaseException:
            self._source_manager.end_branch()
            raise

        # Guardrail: if consolidation LLM didn't run_target, execute directly
        if not self._executor._run_target_called:
            if not self._source_manager.has_branch_changes():
                self._record_integration_lessons(response or "")
                self._source_manager.end_branch()
                self._compact_after_consolidation(
                    candidate_summary,
                    disposition=(
                        "No integration changes were applied; the verified candidate "
                        "was not accepted and the original source tree remains active."
                    ),
                    preserve_source_evidence=True,
                )
                await self._log(
                    "Consolidation produced no net filesystem change; verification "
                    "was skipped and the transaction was rolled back.",
                    role="error",
                )
                return True
            await self._log("  ⚠️  Consolidation skipped run_target — auto-executing", role="system")
            try:
                run_result = await self._executor._run_target()
            except Exception as error:
                self._record_integration_lessons(response or "")
                self._source_manager.end_branch()
                self._compact_after_consolidation(
                    candidate_summary,
                    disposition=(
                        "Automatic integration verification failed before producing "
                        f"a result ({type(error).__name__}); all edits were rolled back."
                    ),
                    preserve_source_evidence=True,
                )
                await self._log(f"Consolidation execution failed: {error}", role="error")
                return True
            from eleos.core.conversation import ToolCall as _TC
            _fake_tc = _TC(id="guardrail", name="run_target", arguments={})
            await self._log_tool_call(_fake_tc, run_result, initiated_by="harness")
            response = (response or "") + f"\n\nFINAL_TIME: {self._extract_wall_time(run_result) or 'unknown'}"

        # Consolidation knowledge matters even when the integrated candidate is later
        # rejected by verification or the benchmark gate.
        self._record_integration_lessons(response or "")

        if self._executor._last_run_valid is not True:
            self._source_manager.end_branch()
            self._compact_after_consolidation(
                candidate_summary,
                disposition=(
                    "Mechanical verification failed; all integration edits were "
                    "rolled back and the original source tree remains active."
                ),
                preserve_source_evidence=True,
            )
            await self._log(
                "Consolidation failed mechanical verification; all integration edits were rolled back.",
                role="error",
            )
            return True

        if self._is_repair():
            repaired = self._executor._last_run_result
            assert repaired is not None
            self._source_manager.commit_branch()
            self._compact_after_consolidation(
                candidate_summary,
                disposition=(
                    "The repair candidate passed mechanical verification and was "
                    "committed as the current source baseline."
                ),
                preserve_source_evidence=False,
            )
            self._repair_completed = True
            self._state.best_time_s = repaired.wall_time_s
            self._state.current_time_s = repaired.wall_time_s
            self._state.speedup = 1.0
            self._state.accepted_changes += 1
            self._state.history.append(AcceptedChangeRecord(
                sequence=self._state.accepted_changes,
                wall_time_s=repaired.wall_time_s,
                speedup=1.0,
                correct=True,
                description=(
                    "Repair candidate integration; reproducer and all "
                    "correctness checks passed"
                ),
            ))
            await self._update_state()
            await self._log(
                "Repair objective reached: reproducer exits successfully and all "
                "correctness checks pass.",
                role="agent",
            )
            return False

        measurement = await self._measure_candidate_against_reference(
            "consolidated candidate"
        )
        if measurement is None:
            failure = self._mechanical_failure_description()
            self._source_manager.end_branch()
            self._compact_after_consolidation(
                candidate_summary,
                disposition=(
                    "Stable verified timing could not be produced; all integration "
                    "edits were rolled back and the original source tree remains "
                    f"active. Mechanical evidence: {failure}"
                ),
                preserve_source_evidence=True,
            )
            await self._log(
                "Consolidation could not produce stable verified timing samples; "
                f"edits rolled back. {failure}",
                role="error",
            )
            return True
        comparison = measurement.comparison
        if not comparison.accepted:
            self._source_manager.end_branch()
            self._compact_after_consolidation(
                candidate_summary,
                disposition=(
                    "The benchmark gate rejected the integration; all edits were "
                    "rolled back and the original source tree remains active."
                ),
                preserve_source_evidence=True,
            )
            await self._log(
                f"Consolidation rejected by benchmark gate: {comparison.reason}. Edits rolled back.",
                role="error",
            )
            return True
        self._source_manager.commit_branch()

        final_time = comparison.candidate_median_s
        self._best_samples = self._timing_samples(measurement.candidate_result)
        self._state.best_time_s = final_time
        self._state.current_time_s = final_time
        self._state.speedup = self._state.baseline_time_s / final_time

        # Record history
        self._state.accepted_changes += 1
        self._state.history.append(AcceptedChangeRecord(
            sequence=self._state.accepted_changes,
            wall_time_s=self._state.best_time_s,
            speedup=self._state.baseline_time_s / self._state.best_time_s if self._state.best_time_s > 0 else 1.0,
            correct=True,
            description=(
                "Candidate integration; "
                f"{comparison.relative_improvement * 100:.2f}% vs prior best"
            ),
        ))
        await self._update_state()
        self._compact_after_consolidation(
            candidate_summary,
            disposition=(
                "The candidate passed correctness and benchmark gates and was committed "
                "as the current source baseline."
            ),
            preserve_source_evidence=False,
        )

        current_x = self._state.baseline_time_s / self._state.best_time_s if self._state.best_time_s > 0 else 1.0
        if self._objective_met():
            await self._log(f"\n🎯 Objective reached: {self._gap_description()}", role="agent")
            return False

        return True

    def _parse_final_time(self, text: str) -> float | None:
        """Parse FINAL_TIME from consolidation response."""
        match = re.search(r"FINAL_TIME:\s*([\d.]+)", text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass
        return None

    def _extract_wall_time(self, run_result: str) -> str | None:
        """Extract wall_time_s value from run_target JSON output."""
        match = re.search(r'"wall_time_s"\s*:\s*([0-9.]+)', run_result)
        return match.group(1) if match else None

    def _record_hypothesis_outcome(self, result: BranchResult) -> None:
        """Keep one evidence-classified outcome visible to later strategy."""
        summary = result.summary or compact_attempt_summary(
            result.direction, result.description
        )
        timing = (
            f"; measured {result.time_s:.4f}s"
            if result.time_s is not None else ""
        )
        self._hypothesis_history.append(
            f"- {result.outcome}{timing}: {summary}"
        )

    def _record_integration_lessons(self, text: str) -> None:
        """Keep explicit integration lessons visible to later strategy."""
        if "LESSONS:" not in text:
            return
        section = text.split("LESSONS:", 1)[1]
        for marker in (
            "DIRECTIONS:",
            "OBJECTIVE_MET",
            "RESULT:",
        ):
            if marker in section:
                section = section.split(marker, 1)[0]
        lesson = section.strip()
        if not lesson or lesson.lower() == "none":
            return
        self._integration_lessons.append(lesson)

    def _register_hypothesis(self, direction: str) -> tuple[str, int]:
        """Persist a strategy direction before any branch work begins."""
        self._hypothesis_sequence += 1
        sequence = self._hypothesis_sequence
        hypothesis_id = f"{self._artifacts.session_id}-h{sequence:04d}"
        tree = getattr(self, "_exploration", None)
        parent = tree.current if tree else None
        self._hypothesis_library.save(HypothesisRecord(
            hypothesis_id=hypothesis_id,
            exploration_direction_id=parent.id if parent else None,
            method_session_id=parent.method.id if parent and parent.method else None,
            session_id=self._artifacts.session_id,
            sequence=sequence,
            target=self._target,
            optimization_mode=self._optimization_mode.value,
            objective=self._objective,
            direction=direction,
            scope=direction_scope(direction),
            direction_fingerprint=direction_fingerprint(direction),
            baseline_time_s=self._state.baseline_time_s,
            best_time_s=self._state.best_time_s,
        ))
        return hypothesis_id, sequence

    def _repeated_blocker_for_direction(
        self, direction: str
    ) -> HypothesisRecord | None:
        """Find a prior blocked direction with the same concrete mechanism."""
        direction_terms = blocker_tokens(direction)
        if len(direction_terms) < 3:
            return None
        session_records = getattr(self._hypothesis_library, "session_records", None)
        if session_records is None:
            return None
        records = session_records(
            self._artifacts.session_id,
            status="blocked",
        )
        best: tuple[float, HypothesisRecord] | None = None
        for record in records:
            if record.diagnostics:
                continue  # Checked experiments enforce fresh prerequisites at execution.
            reason = record.blocked_reason or record.description
            if _candidate_step_reported_as_blocker(record.description or reason):
                continue  # Older archives could classify candidate work as externally blocked.
            blocker_terms = blocker_tokens(reason)
            prior_direction_terms = blocker_tokens(record.direction)
            overlap = direction_terms & blocker_terms
            direction_overlap = direction_terms & prior_direction_terms
            if len(overlap) < 3 and len(direction_overlap) < 3:
                continue
            blocker_similarity = (
                len(overlap) / min(len(direction_terms), len(blocker_terms))
                if blocker_terms else 0.0
            )
            direction_similarity = (
                len(direction_overlap)
                / min(len(direction_terms), len(prior_direction_terms))
                if prior_direction_terms else 0.0
            )
            similarity = max(blocker_similarity, direction_similarity)
            if similarity < 0.35:
                continue
            if best is None or similarity > best[0]:
                best = (similarity, record)
        return best[1] if best is not None else None

    @staticmethod
    def _declares_new_blocker_evidence(direction: str) -> bool:
        """Allow a blocked mechanism only with an explicit changed condition."""
        return bool(re.search(
            r"\b(?:new\s+evidence|changed\s+condition)\s*:",
            direction,
            flags=re.IGNORECASE,
        ))

    def _mark_hypothesis_running(self, hypothesis_id: str) -> None:
        """Record that an already-persisted hypothesis entered execution."""
        record = self._hypothesis_library.get(hypothesis_id)
        if record is not None:
            self._hypothesis_library.save(replace(record, status="running"))

    def _finish_hypothesis(
        self, hypothesis_id: str, result: BranchResult
    ) -> None:
        """Attach the benchmark gate's mechanical outcome to a hypothesis."""
        record = self._hypothesis_library.get(hypothesis_id)
        if record is None:
            return
        # The durable record includes any promotion that occurred after the
        # transaction-free checkpoint, including on cancellation or crash recovery.
        result.direction = record.direction
        speedup = (
            self._state.baseline_time_s / result.time_s
            if result.time_s is not None and result.time_s > 0
            else None
        )
        status = "accepted" if result.success else result.outcome
        summary = result.summary or compact_attempt_summary(
            record.direction, result.description
        )
        result.summary = summary
        blocked_reason = (
            normalize_blocker_reason(result.blocked_reason or result.description)
            if result.outcome == "blocked" else ""
        )
        result.blocked_reason = blocked_reason
        result.blocker_fingerprint = (
            result.blocker_fingerprint or blocker_fingerprint(blocked_reason)
            if blocked_reason else ""
        )
        work = getattr(self, "_direction_work", None)
        diagnostics = work.diagnostics if work else record.diagnostics
        stats = work.summary(result) if work else record.work
        if getattr(self, "_exploration", None):
            self._exploration.record(record.sequence, "verified" if result.success else status,
                                     result.description, result.time_s)
        self._hypothesis_library.save(replace(
            record,
            status=status,
            candidate_time_s=result.time_s,
            speedup=speedup,
            description=result.description,
            summary=summary,
            candidate_id=result.candidate_id,
            blocked_reason=blocked_reason,
            blocker_fingerprint=result.blocker_fingerprint,
            diagnostics=diagnostics,
            work=stats,
            next_action=redact_sensitive_text(result.next_action),
        ))
        self._log_transcript("branch_outcome", {
            "actor": "harness",
            "hypothesis_id": hypothesis_id,
            "sequence": record.sequence,
            "status": status,
            "description": result.description,
            "summary": summary,
            "error": result.error,
            "candidate_id": result.candidate_id,
            "blocked_reason": blocked_reason,
            "blocker_fingerprint": result.blocker_fingerprint,
            "work": stats,
            "next_action": result.next_action,
        })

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
            await self._run_strategy_cycle()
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
            await self._run_strategy_cycle()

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
            self._best_samples = list(candidate_samples)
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
            lines.append(
                f"- Mode: optimize | Baseline: {baseline:.4f}s | "
                f"Current Best: v{accepted_count} {best:.4f}s ({speedup:.2f}x) | "
                f"Gap: {self._gap_description()}"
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
        if not self._is_repair() and self._objective_met() and unaccepted_streak >= 3:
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
            self._trunk.add_system(
                build_flexible_system_prompt(
                    constraints=self._constraints,
                    measurement_plan=self._discovery.plan.measurement_plan.to_prompt(),
                    validation_plan=self._discovery.plan.validation_plan.to_prompt(),
                    session_goal="repair" if self._is_repair() else "optimize",
                    minimum_improvement=self._config.minimum_improvement,
                ),
                cache=True,
            )
            tracked_files = tuple(sorted(self._source_manager.get_tracked_files()))
            visible_files = list(dict.fromkeys((*tracked_files, *self._discovery.inventory[:80])))
            file_listing = "\n".join(visible_files) or "(expand relevant paths with list_files/search)"
            self._trunk.add_user(
                build_flexible_kickoff_message(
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

        await self._log("\n--- Flexible Engineering Loop ---", role="agent")
        self._state.state = AgentState.OPTIMIZING
        await self._update_state()
        self._source_manager.begin_branch(f"flexible-v{self._state.accepted_changes}")
        final_reply: str | None = None
        try:
            final_reply = await self._tool_loop(self._trunk, "flexible")
        except _SessionFinishRequested:
            await self._log(
                "Finishing at user request; rolling back uncommitted edits to the last accepted checkpoint.",
                role="agent",
            )
        finally:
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

    async def _run_strategy_cycle(self) -> None:
        """Continue from a verified baseline and transaction-free trunk state."""
        self._ensure_control_state()
        if getattr(self, "_flexible_exploration", False):
            await self._run_flexible_cycle()
            return

        tree = getattr(self, "_exploration", None)
        explore_all = tree is not None and not self._is_repair()
        if self._objective_met() and not explore_all:
            await self._log(
                f"Objective already satisfied by baseline: {self._gap_description()}",
                role="agent",
            )
        else:
            # Evidence drives this loop. It has no call, retry, hypothesis, or phase
            # count that can terminate work while material progress remains possible.
            while explore_all or not self._objective_met():
                if self._session_finish_event.is_set():
                    break
                self._direction_work = DirectionWork()
                try:
                    direction = await self._strategize()
                except _SessionFinishRequested:
                    self._direction_work = None
                    break
                if direction is None:
                    self._direction_work = None
                    break

                hypothesis_id, sequence = self._register_hypothesis(direction)
                self._mark_hypothesis_running(hypothesis_id)
                trial = tree.current_experiment if tree else None
                purpose = "repair" if self._is_repair() else "optimize"
                if hasattr(self, "_events"):
                    await self._events.emit(EventKind.CONTEXT, {
                        "ui_event": "round_start",
                        "round": sequence,
                        "purpose": trial.kind if trial else purpose,
                        "direction": direction,
                        "hypothesis_id": hypothesis_id,
                    })
                self._pending_hypothesis_checkpoint = {
                    "hypothesis_id": hypothesis_id,
                    "sequence": sequence,
                    "direction": direction,
                }
                self._save_checkpoint()
                try:
                    result = await self._run_branch(direction, sequence)
                except BaseException as error:
                    error_text = redact_sensitive_text(str(error))
                    result = BranchResult(
                        direction=direction,
                        success=False,
                        description=(
                            "hypothesis interrupted after transactional rollback: "
                            f"{type(error).__name__}: {error_text}"
                        ),
                        error=error_text,
                        hypothesis_id=hypothesis_id,
                        outcome="inconclusive",
                    )
                    self._finish_hypothesis(hypothesis_id, result)
                    self._direction_work = None
                    self._record_hypothesis_outcome(result)
                    if hasattr(self, "_events"):
                        await self._events.emit(EventKind.CONTEXT, {
                            "ui_event": "round_result",
                            "round": sequence,
                            "purpose": trial.kind if trial else purpose,
                            "direction": result.direction,
                            "hypothesis_id": hypothesis_id,
                            "outcome": result.outcome,
                            "success": result.success,
                            "description": result.description,
                            "summary": result.summary,
                            "time_s": result.time_s,
                            "baseline_time_s": self._state.baseline_time_s,
                            "best_time_s": self._state.best_time_s,
                        })
                    self._pending_hypothesis_checkpoint = None
                    self._save_checkpoint()
                    raise

                self._pending_hypothesis_checkpoint = None
                result.hypothesis_id = hypothesis_id
                self._finish_hypothesis(hypothesis_id, result)
                self._direction_work = None
                self._record_hypothesis_outcome(result)
                if hasattr(self, "_events"):
                    await self._events.emit(EventKind.CONTEXT, {
                        "ui_event": "round_result",
                        "round": sequence,
                        "purpose": trial.kind if trial else ("diagnose" if result.outcome == "diagnosed" else purpose),
                        "direction": result.direction,
                        "hypothesis_id": hypothesis_id,
                        "outcome": result.outcome,
                        "success": result.success,
                        "description": result.description,
                        "summary": result.summary,
                        "time_s": result.time_s,
                        "baseline_time_s": self._state.baseline_time_s,
                        "best_time_s": self._state.best_time_s,
                    })

                if self._session_finish_event.is_set():
                    self._save_checkpoint()
                    break

                if result.success:
                    prior_version = self._state.accepted_changes
                    try:
                        should_continue = await self._consolidate(result)
                    except _SessionFinishRequested:
                        self._save_checkpoint()
                        break
                    if trial:
                        trial.integration = "committed" if self._state.accepted_changes > prior_version else "rolled_back"
                        tree.revision += 1
                        if self._repair_completed:
                            tree.finish_repair(sequence)
                    self._save_checkpoint()
                    if not should_continue and not explore_all:
                        break
                else:
                    self._save_checkpoint()

        # DONE
        self._state.state = (
            AgentState.BLOCKED
            if self._blocked_reason and (explore_all or not self._objective_met())
            else AgentState.DONE
        )
        await self._update_state()

        if self._session_finish_event.is_set():
            suffix = (
                f" Reason: {self._session_finish_reason}"
                if self._session_finish_reason else ""
            )
            await self._log(
                "Finishing at user request from the last accepted source baseline."
                + suffix,
                role="agent",
            )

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
                f"({final_x:.2f}x speedup)"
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

        tree = getattr(self, "_exploration", None)
        if tree and tree.directions:
            lines.extend(["## Exploration", "", tree.overview, ""])
            for direction in tree.directions:
                lines.extend([f"### {direction.id} · {direction.title} [{direction.status}]", "",
                              direction.question, "", direction.conclusion, ""])
                if direction.prediction:
                    lines.extend([f"Prediction: {direction.prediction}", ""])
                for n, implication in direction.findings.items():
                    lines.append(f"- Evidence #{n}: {implication}")
                for method in direction.sessions:
                    lines.append(f"- {method.id} · {method.title} [{method.status}] {method.conclusion}")
                    for trial in method.experiments:
                        lines.append(f"  - #{trial.sequence} · {trial.variant} vs {trial.control} "
                                     f"[{trial.status}] {trial.integration}")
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

        lines.append("## Hypothesis Outcomes\n")
        if self._hypothesis_history:
            lines.append("\n\n".join(self._hypothesis_history))
        else:
            lines.append(
                "No repair attempts were recorded in this session."
                if self._is_repair()
                else "No optimization attempts were recorded in this session."
            )
        lines.append("")

        work_records = [
            record for record in self._hypothesis_library.session_records(self._artifacts.session_id)
            if record.work
        ]
        if work_records:
            lines.extend([
                "## Work by Hypothesis",
                "",
                "Strategy and branch activity. Token counts use provider-reported usage "
                "and exclude exact local cache hits. Total includes provider-cached input and output. "
                "Missing usage makes reported counts lower bounds. Consolidation is recorded in the transcript.",
                "",
                "| Direction | Worker requests | Local cache hits | Total tokens | Uncached input | Output | Missing usage | "
                "Diagnostic seconds | Shell seconds | Skipped steps | run_target calls | "
                "Valid candidates | Measurement |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ])
            for record in work_records:
                work = record.work
                if "worker_requests" not in work:
                    # An interrupted transaction may have saved only its latest
                    # mechanical failure before it reached the accounting boundary.
                    lines.append(f"| {record.sequence} | " + " | ".join(["unrecorded"] * 12) + " |")
                    continue
                lines.append(
                    f"| {record.sequence} | {work['worker_requests']} | "
                    f"{work['exact_cache_hits']} | {work.get('total_tokens', 'unrecorded')} | "
                    f"{work['uncached_input_tokens']} | {work['output_tokens']} | "
                    f"{work['responses_without_usage']} | {work['diagnostic_wall_time_s']:.2f} | "
                    f"{work['shell_wall_time_s']:.2f} | {work['skipped_steps']} | "
                    f"{work['run_target_calls']} | {work['valid_candidates']} | "
                    f"{work['measurement_status']} |"
                )
            lines.append("")

        if self._integration_lessons:
            lines.append("## Integration Lessons\n")
            lines.append("\n\n".join(self._integration_lessons))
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

    # --- Parsing Helpers ---

    def _strategy_result(self, text: str) -> tuple[str, str] | None:
        """Read a single top-level decision from the final strategy response."""
        if re.search(r"<(?:tool_calls?|invoke)\b", text, re.IGNORECASE):
            return None
        headers = list(_STRATEGY_HEADER.finditer(text))
        if len(headers) != 1:
            return None
        header = headers[0]
        kind = header.group(1)
        body = text[header.end():].strip().removesuffix("```").strip()
        if kind == "DIRECTIONS":
            directions = self._extract_numbered_lines(body)
            if not directions:
                return None
            value = directions[0]
            note = re.split(r"\s+(?:\*\*)?BLOCKED:(?:\*\*)?\s*", value, maxsplit=1)
            if len(note) == 2 and _candidate_step_reported_as_blocker(note[1]):
                value = note[0]
        elif kind == "BLOCKED":
            value = self._parse_blocked(body)
        else:
            value = self._parse_unreachable(body)
        return (kind, value) if value else None

    def _extract_numbered_lines(self, text: str) -> list[str]:
        """Extract numbered list items (1. xxx, 2. xxx) from text."""
        lines: list[str] = []
        for line in text.strip().split("\n"):
            line = line.strip()
            # Match "1. ...", "2. ...", "1) ...", etc.
            m = re.match(r"^\d+[\.\)]\s*(.+)", line)
            if m:
                content = m.group(1).strip()
                # Filter out short/irrelevant lines — directions should be substantial
                if len(content) > 20:
                    lines.append(content)
        return lines

    def _parse_branch_result(self, text: str, direction: str) -> BranchResult:
        """Parse RESULT block from branch LLM response.

        Falls back to scanning for run_target JSON output if no RESULT block found.
        """
        result = BranchResult(direction=direction, success=False, description="no result reported")

        if "RESULT:" in text:
            section = text.split("RESULT:")[-1].strip()

            for line in section.split("\n"):
                line = line.strip()
                if line.startswith("status:"):
                    status = line.split(":", 1)[1].strip().lower()
                    if status in {"success", "verified"}:
                        result.success = True
                        result.outcome = "accepted"
                    elif status == "falsified":
                        result.outcome = "falsified"
                    elif status == "diagnosed":
                        result.outcome = "diagnosed"
                    elif status == "needs_candidate":
                        result.outcome = "needs_candidate"
                    elif status == "blocked":
                        result.outcome = "blocked"
                    else:
                        result.outcome = "inconclusive"
                elif line.startswith("time_s:"):
                    try:
                        result.time_s = float(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("description:"):
                    result.description = line.split(":", 1)[1].strip()
                elif line.startswith("next_action:"):
                    result.next_action = line.split(":", 1)[1].strip()[:500]
            if result.outcome == "blocked":
                result.blocked_reason = result.description
            return result

        # Fallback: try to extract wall_time_s from run_target JSON output in text
        time_match = re.search(r'"wall_time_s"\s*:\s*([0-9.]+)', text)
        baseline_match = re.search(r'"stdout_matches_baseline"\s*:\s*true', text, re.IGNORECASE)

        if time_match and baseline_match:
            time_s = float(time_match.group(1))
            result.time_s = time_s
            # Only count as success if it's actually faster than baseline
            if time_s < self._state.baseline_time_s:
                result.success = True
                result.outcome = "accepted"
                result.description = f"Optimization applied ({time_s:.4f}s, inferred from run_target)"
            else:
                result.success = False
                result.outcome = "falsified"
                result.description = f"Correct output but slower ({time_s:.4f}s >= {self._state.baseline_time_s:.4f}s baseline)"
        elif time_match:
            # run_target was called but output didn't match or exitcode != 0
            exit_match = re.search(r'"exit_code"\s*:\s*(\d+)', text)
            if exit_match and exit_match.group(1) != "0":
                result.description = f"run_target exited with code {exit_match.group(1)}"
            elif baseline_match is None:
                result.description = "run_target output did not match baseline"

        return result

    def _parse_blocked(self, section: str) -> str:
        """Extract a concrete external blocker from a BLOCKED block."""
        values: list[str] = []
        for line in section.strip().splitlines():
            line = line.strip()
            if line.startswith("reason:"):
                values.append(line.split(":", 1)[1].strip())
            elif line.startswith("needed:"):
                values.append(f"Needed: {line.split(':', 1)[1].strip()}")
        return " | ".join(values) if values else section.strip()[:500]

    def _parse_unreachable(self, section: str) -> str:
        """Extract reason from UNREACHABLE: block."""
        lines = []
        for line in section.strip().split("\n"):
            line = line.strip()
            if line.startswith("reason:"):
                lines.append(line.split(":", 1)[1].strip())
            elif line.startswith("suggestion:"):
                lines.append(f"Suggestion: {line.split(':', 1)[1].strip()}")
            elif line.startswith("achieved:"):
                lines.append(f"Best achievable: {line.split(':', 1)[1].strip()}")
        return " | ".join(lines) if lines else section.strip()[:200]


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
