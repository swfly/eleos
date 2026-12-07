"""High-level API consumed by Textual, headless CLI, and future frontends."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from eleos.engine.events import EventBus, EventKind
from eleos.core.session_artifacts import SessionArtifacts
from eleos.core.user_input import UserInputMailbox
from eleos.messages import LogMessage
from eleos.projects import (
    ExecutionPlan,
    OptimizationMode,
    PlanOverrides,
    SessionContract,
)
from eleos.shell.runner import RunResult

if TYPE_CHECKING:
    from eleos.core.agent import Agent


@dataclass(frozen=True)
class PreflightEvidence:
    """A confirmed baseline result reusable by the accepted session goal."""

    measurement: RunResult
    validation_count: int = 0
    expected_failure: bool = False


@dataclass(frozen=True)
class EngineConfig:
    project_dir: Path
    target: str
    workload: str | None = None
    objective: str = "2x speedup"
    model: str = "gpt-4o-mini"
    observer_model: str | None = None
    reasoning_effort: str | None = None
    observer_reasoning_effort: str | None = None
    cache_enabled: bool = True
    plan_overrides: PlanOverrides = field(default_factory=PlanOverrides)
    benchmark_runs: int = 0
    minimum_improvement: float = 0.0
    trial_timeout_s: float = 0.0
    optimization_mode: OptimizationMode = OptimizationMode.RUNTIME
    constraints: tuple[str, ...] = ()
    setup_transcript: tuple[dict, ...] = ()
    session_contract: SessionContract | None = None
    # Legacy mirror for callers that have not migrated to SessionContract.
    execution_plan: ExecutionPlan | None = None
    preflight_evidence: PreflightEvidence | None = None
    flexible_exploration: bool = False


class EngineSession:
    """Owns one optimization run without depending on a UI framework."""

    def __init__(
        self,
        config: EngineConfig,
        events: EventBus | None = None,
        *,
        session_artifacts: SessionArtifacts | None = None,
        resume_checkpoint: dict | None = None,
        user_input: UserInputMailbox | None = None,
    ) -> None:
        self.config = config
        self.events = events or EventBus()
        self.agent: Agent | None = None
        self._prepare_lock = asyncio.Lock()
        self._session_artifacts = session_artifacts
        self._resume_checkpoint = resume_checkpoint
        self.user_input = user_input or UserInputMailbox()

    @classmethod
    def from_archive(
        cls,
        project_dir: Path,
        session_ref: str,
        events: EventBus | None = None,
        user_input: UserInputMailbox | None = None,
    ) -> "EngineSession":
        """Construct an engine from a selected durable session archive."""
        artifacts = SessionArtifacts.open_for_resume(project_dir, session_ref)
        checkpoint = artifacts.read_checkpoint()
        raw_config = checkpoint.get("config")
        if not isinstance(raw_config, dict):
            raise ValueError("Session checkpoint has no engine configuration")
        contract = SessionContract.from_dict(
            project_dir.resolve(), raw_config.get("contract")
        )
        config = EngineConfig(
            project_dir=project_dir.resolve(),
            target=contract.plan.target,
            workload=contract.workload,
            objective=contract.objective,
            model=str(raw_config.get("model") or "gpt-4o-mini"),
            observer_model=str(
                raw_config.get("observer_model")
                or raw_config.get("model")
                or "gpt-4o-mini"
            ),
            reasoning_effort=(
                str(raw_config["reasoning_effort"])
                if raw_config.get("reasoning_effort") is not None
                else None
            ),
            observer_reasoning_effort=(
                str(raw_config["observer_reasoning_effort"])
                if raw_config.get("observer_reasoning_effort") is not None
                else (
                    str(raw_config["reasoning_effort"])
                    if raw_config.get("reasoning_effort") is not None
                    else None
                )
            ),
            cache_enabled=bool(raw_config.get("cache_enabled", True)),
            benchmark_runs=int(raw_config.get("benchmark_runs", 0)),
            minimum_improvement=float(raw_config.get("minimum_improvement", 0.0)),
            trial_timeout_s=float(raw_config.get("trial_timeout_s", 0.0)),
            optimization_mode=contract.mode,
            constraints=contract.constraints,
            session_contract=contract,
            execution_plan=contract.plan,
            flexible_exploration=bool(raw_config.get("flexible_exploration", False)),
        )
        return cls(
            config,
            events,
            session_artifacts=artifacts,
            resume_checkpoint=checkpoint,
            user_input=user_input,
        )

    def _create_agent(self) -> Agent:
        from eleos.core.agent import Agent

        contract = self.config.session_contract
        return Agent(
            target=contract.plan.target if contract is not None else self.config.target,
            workload=contract.workload if contract is not None else self.config.workload,
            objective=contract.objective if contract is not None else self.config.objective,
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            project_dir=self.config.project_dir,
            events=self.events,
            cache_enabled=self.config.cache_enabled,
            plan_overrides=self.config.plan_overrides,
            benchmark_runs=self.config.benchmark_runs,
            minimum_improvement=self.config.minimum_improvement,
            trial_timeout_s=self.config.trial_timeout_s,
            optimization_mode=(
                contract.mode if contract is not None
                else self.config.optimization_mode
            ),
            constraints=(
                contract.constraints if contract is not None
                else self.config.constraints
            ),
            setup_transcript=self.config.setup_transcript,
            session_contract=contract,
            execution_plan=(
                contract.plan if contract is not None
                else self.config.execution_plan
            ),
            initial_baseline=(
                self.config.preflight_evidence.measurement
                if self.config.preflight_evidence is not None
                else None
            ),
            initial_validation_count=(
                self.config.preflight_evidence.validation_count
                if self.config.preflight_evidence is not None
                else 0
            ),
            session_artifacts=self._session_artifacts,
            resume_checkpoint=self._resume_checkpoint,
            user_input=self.user_input,
            observer_model=self.config.observer_model or self.config.model,
            observer_reasoning_effort=(
                self.config.observer_reasoning_effort
                if self.config.observer_reasoning_effort is not None
                else self.config.reasoning_effort
            ),
            flexible_exploration=self.config.flexible_exploration,
        )

    async def prepare(self) -> Agent:
        if self.agent is not None:
            return self.agent
        async with self._prepare_lock:
            if self.agent is None:
                await self.events.emit(
                    EventKind.LOG,
                    LogMessage("Inspecting project and preparing execution plan..."),
                )
                self.agent = await asyncio.to_thread(self._create_agent)
        return self.agent

    async def run(self) -> None:
        agent = await self.prepare()
        await agent.run()

    async def add_user_context(self, text: str) -> None:
        """Queue user information for the next LLM request in this session."""
        self.user_input.put(text)

    async def ask_observer(self, question: str) -> str:
        """Ask the read-only Observer about evidence in this session archive."""
        agent = await self.prepare()
        return await agent.ask_observer(question)

    async def reject_current_direction(self, reason: str = "") -> str | None:
        """Reject the active branch direction, returning its label when accepted."""
        agent = await self.prepare()
        return agent.reject_current_direction(reason)

    async def request_finish(self, reason: str = "") -> str | None:
        """Finish normally from the last accepted source baseline."""
        agent = await self.prepare()
        return agent.request_finish(reason)

    async def resume_provider(self) -> bool:
        """Resume an Agent request paused after provider reconnect failures."""
        agent = await self.prepare()
        return agent.resume_provider()
