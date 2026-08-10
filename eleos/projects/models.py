"""Backend-free contracts shared by init, runtime, and the agent."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class OptimizationMode(str, Enum):
    """Human-facing description of the objective, never a backend selector."""

    RUNTIME = "runtime"
    BUILD = "build"


class SessionGoal(str, Enum):
    """Generic acceptance policy declared by the init-time contract."""

    OPTIMIZE = "optimize"
    REPAIR = "repair"


@dataclass(frozen=True)
class PlanOverrides:
    """Explicit user command/path constraints supplied to init."""

    build_commands: tuple[str, ...] = ()
    run_command: str | None = None
    test_commands: tuple[str, ...] = ()
    artifacts: tuple[str, ...] = ()
    build_inputs: tuple[str, ...] = ()
    reset_paths: tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        return bool(
            self.build_commands or self.run_command or self.test_commands
            or self.artifacts or self.build_inputs or self.reset_paths
        )


@dataclass(frozen=True)
class CommandSpec:
    argv: tuple[str, ...]
    cwd: str = "."
    env: tuple[tuple[str, str], ...] = ()
    timeout_s: float = 300.0
    label: str = "command"
    stdin: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "cwd": self.cwd,
            "env": dict(self.env),
            "timeout_s": self.timeout_s,
            "label": self.label,
            "stdin": self.stdin,
        }

    def to_prompt(self) -> str:
        """Render the exact executable command without losing runtime fields."""
        return json.dumps(
            self.as_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class ValidationStep:
    """One command plus backend-free assertions over its captured result."""

    command: CommandSpec
    purpose: str = "correctness check"
    required: bool = True
    allowed_exit_codes: tuple[int, ...] = (0,)
    stdout_contains: tuple[str, ...] = ()
    stderr_contains: tuple[str, ...] = ()
    stdout_regex: tuple[str, ...] = ()
    stderr_regex: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "command": self.command.as_dict(),
            "purpose": self.purpose,
            "required": self.required,
            "allowed_exit_codes": list(self.allowed_exit_codes),
            "stdout_contains": list(self.stdout_contains),
            "stderr_contains": list(self.stderr_contains),
            "stdout_regex": list(self.stdout_regex),
            "stderr_regex": list(self.stderr_regex),
        }

    def assertion_summary(self) -> str:
        checks = [f"exit in {list(self.allowed_exit_codes)}"]
        checks.extend(f"stdout contains {value!r}" for value in self.stdout_contains)
        checks.extend(f"stderr contains {value!r}" for value in self.stderr_contains)
        checks.extend(f"stdout matches /{value}/" for value in self.stdout_regex)
        checks.extend(f"stderr matches /{value}/" for value in self.stderr_regex)
        return "; ".join(checks)


@dataclass(frozen=True)
class ValidationPlan:
    steps: tuple[ValidationStep, ...] = ()
    source: str = "llm-init"
    confirmation: str = "unconfirmed"

    @property
    def commands(self) -> tuple[CommandSpec, ...]:
        return tuple(step.command for step in self.steps)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "confirmation": self.confirmation,
            "steps": [step.as_dict() for step in self.steps],
        }

    def to_prompt(self) -> str:
        if not self.steps:
            return "No extra validation command; exact benchmark output remains required."
        return "\n".join(
            f"{index}. {step.purpose}: {step.command.to_prompt()} "
            f"({step.assertion_summary()}; {'required' if step.required else 'optional'})"
            for index, step in enumerate(self.steps, 1)
        )


@dataclass(frozen=True)
class ResultAssertions:
    """Backend-free assertions over one captured command result."""

    stdout_contains: tuple[str, ...] = ()
    stderr_contains: tuple[str, ...] = ()
    stdout_regex: tuple[str, ...] = ()
    stderr_regex: tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        return bool(
            self.stdout_contains
            or self.stderr_contains
            or self.stdout_regex
            or self.stderr_regex
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "stdout_contains": list(self.stdout_contains),
            "stderr_contains": list(self.stderr_contains),
            "stdout_regex": list(self.stdout_regex),
            "stderr_regex": list(self.stderr_regex),
        }

    def assertion_summary(self) -> str:
        checks = [f"stdout contains {value!r}" for value in self.stdout_contains]
        checks.extend(f"stderr contains {value!r}" for value in self.stderr_contains)
        checks.extend(f"stdout matches /{value}/" for value in self.stdout_regex)
        checks.extend(f"stderr matches /{value}/" for value in self.stderr_regex)
        return "; ".join(checks) or "none"


@dataclass(frozen=True)
class MeasurementPlan:
    """Complete recipe for one measured sample and its correctness output."""

    timed_commands: tuple[CommandSpec, ...]
    reset_paths: tuple[str, ...] = ()
    prepare_commands: tuple[CommandSpec, ...] = ()
    observation_commands: tuple[CommandSpec, ...] = ()
    metric_command: CommandSpec | None = None
    output_command: CommandSpec | None = None
    output_command_input: str | None = None
    completion_assertions: ResultAssertions = field(default_factory=ResultAssertions)
    fresh_output_paths: tuple[str, ...] = ()
    suggested_repeats: int = 0
    description: str = "target wall time"
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.timed_commands:
            raise ValueError("MeasurementPlan requires at least one timed command")
        if not 0 <= self.suggested_repeats <= 20:
            raise ValueError("suggested_repeats must be between 0 and 20")

    def as_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "reset_paths": list(self.reset_paths),
            "prepare_commands": [item.as_dict() for item in self.prepare_commands],
            "timed_commands": [item.as_dict() for item in self.timed_commands],
            "observation_commands": [item.as_dict() for item in self.observation_commands],
            "metric_command": self.metric_command.as_dict() if self.metric_command else None,
            "output_command": self.output_command.as_dict() if self.output_command else None,
            "output_command_input": self.output_command_input,
            "completion_assertions": self.completion_assertions.as_dict(),
            "fresh_output_paths": list(self.fresh_output_paths),
            "suggested_repeats": self.suggested_repeats,
            "evidence": list(self.evidence),
        }

    def to_prompt(self) -> str:
        def commands(items: tuple[CommandSpec, ...]) -> str:
            return "\n".join(item.to_prompt() for item in items) or "none"

        return (
            f"Metric: {self.description}\n"
            f"Reset: {', '.join(self.reset_paths) or 'none'}\n"
            f"Prepare outside timing: {commands(self.prepare_commands)}\n"
            f"Timed region: {commands(self.timed_commands)}\n"
            f"Metric probe: "
            f"{commands((self.metric_command,)) if self.metric_command else 'external timed-command wall time'}\n"
            f"Output probe: "
            f"{commands((self.output_command,)) if self.output_command else 'last timed command'}\n"
            f"Output probe input: {self.output_command_input or 'none'}\n"
            f"Timed completion evidence: {self.completion_assertions.assertion_summary()}\n"
            f"Fresh output paths: {', '.join(self.fresh_output_paths) or 'none'}\n"
            f"Observations: {commands(self.observation_commands)}"
        )


@dataclass(frozen=True)
class ExecutionPlan:
    """Authoritative session contract. No project type drives its behavior."""

    target: str
    run: CommandSpec
    measurement_plan: MeasurementPlan
    validation_plan: ValidationPlan = field(default_factory=ValidationPlan)
    source_files: tuple[str, ...] = ()
    build_inputs: tuple[str, ...] = ()
    artifacts: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tests(self) -> tuple[CommandSpec, ...]:
        return self.validation_plan.commands


@dataclass(frozen=True)
class DiscoveryReport:
    """Generic repository inventory enriched around an authoritative plan."""

    project_root: Path
    plan: ExecutionPlan
    inventory: tuple[str, ...]
    repository: dict[str, str]

    def to_prompt(self) -> str:
        files = "\n".join(f"  - {path}" for path in self.inventory[:200]) or "  - none"
        evidence = self.plan.measurement_plan.evidence
        rationale = str(
            self.plan.metadata.get(
                "contract_comment",
                self.plan.metadata.get("detector_rationale", ""),
            )
        ).strip()
        return (
            f"Project type label: {self.plan.metadata.get('project_type', 'unspecified')}\n"
            f"Target: {self.plan.target}\n"
            f"Measurement plan:\n{self.plan.measurement_plan.to_prompt()}\n"
            f"Measurement evidence: {', '.join(evidence) or 'none declared'}\n"
            f"Validation plan:\n{self.plan.validation_plan.to_prompt()}\n"
            f"Expected artifacts: {', '.join(self.plan.artifacts) or 'none'}\n"
            f"Contract comment: {rationale or 'none declared'}\n"
            f"Repository: {self.repository}\n"
            f"Generic inventory ({len(self.inventory)} files):\n{files}"
        )

    def to_strategy_prompt(self) -> str:
        """Render non-duplicative repository context for repeated strategy turns.

        Exact measurement and validation plans already live in the cached Agent
        system prompt. Repeating them and the full inventory on every strategy request
        dilutes the evolving evidence ledger without adding authority.
        """
        evidence = self.plan.measurement_plan.evidence
        rationale = str(
            self.plan.metadata.get(
                "contract_comment",
                self.plan.metadata.get("detector_rationale", ""),
            )
        ).strip()
        repository_items: dict[str, str] = {}
        omitted_repository_items = 0
        for key, value in sorted(self.repository.items()):
            bounded_value = str(value)[:600]
            candidate = {**repository_items, str(key): bounded_value}
            rendered = json.dumps(
                candidate,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if len(rendered) > 2_000:
                omitted_repository_items += 1
                continue
            repository_items = candidate
        repository = json.dumps(
            repository_items,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if omitted_repository_items:
            repository += f" ({omitted_repository_items} item(s) omitted)"
        evidence_lines: list[str] = []
        evidence_chars = 0
        for item in evidence:
            bounded = " ".join(str(item).split())[:600]
            if evidence_chars + len(bounded) > 4_000:
                break
            evidence_lines.append(f"  - {bounded}")
            evidence_chars += len(bounded)
        def bounded_paths(values: tuple[str, ...], max_chars: int = 4_000) -> str:
            selected: list[str] = []
            used = 0
            for value in values[:80]:
                item = str(value)
                separator = 2 if selected else 0
                if used + separator + len(item) > max_chars:
                    break
                selected.append(item)
                used += separator + len(item)
            omitted = len(values) - len(selected)
            rendered = ", ".join(selected) or "none declared"
            if omitted:
                rendered += f" ({omitted} path(s) omitted)"
            return rendered

        build_inputs = bounded_paths(self.plan.build_inputs)
        artifacts = bounded_paths(self.plan.artifacts)
        return (
            f"Build inputs: {build_inputs}\n"
            f"Expected artifacts: {artifacts}\n"
            f"Repository metadata: {repository or '{}'}\n"
            f"Contract evidence:\n"
            f"{chr(10).join(evidence_lines) or '  - none declared'}\n"
            f"Contract comment: {rationale[:2_000] or 'none declared'}"
        )
