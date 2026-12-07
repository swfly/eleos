"""Validated, model-authored project detector contract.

The setup model supplies declarative execution, measurement, and validation
data. This module is intentionally free of build-system branches: it converts
that data into the same typed plans consumed by the rest of Eleos.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Any

from eleos.projects.models import (
    CommandSpec,
    ExecutionPlan,
    MeasurementPlan,
    OptimizationMode,
    ResultAssertions,
    SessionGoal,
    ValidationPlan,
    ValidationStep,
)


_SHELL_OPERATORS = {"|", "||", "&&", ";", ">", ">>", "<", "2>", "2>>"}
# Keep cleanup under the validated reset_paths boundary.  Include the native
# PowerShell cmdlet explicitly: ``Remove-Item`` otherwise looks like an
# ordinary ``powershell -Command`` to the argv safety check and can delete an
# existing build tree during Init probing.
_DESTRUCTIVE_PROGRAMS = {
    "rm", "rmdir", "unlink", "del", "erase", "remove-item",
    "remove-itemproperty", "clear-item", "clear-content",
}

_COMMAND_FIELDS = {"argv", "cwd", "env", "timeout_s", "label", "stdin"}
_ASSERTION_FIELDS = {
    "stdout_contains", "stderr_contains", "stdout_regex", "stderr_regex"
}
_MEASUREMENT_FIELDS = {
    "description", "reset_paths", "prepare_commands", "observation_commands",
    "timed_commands", "metric_command", "output_command", "completion_assertions",
    "output_command_input", "fresh_output_paths", "suggested_repeats", "evidence",
}
_CONTRACT_FIELDS = {
    "title", "target", "project_type", "mode", "goal", "workload", "objective",
    "constraints", "modifiable_roots", "build_inputs", "artifacts",
    "validation_steps", "measurement", "rationale",
}


def _reject_unknown_fields(value: dict[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(set(value) - allowed)
    if not unknown:
        return
    misplaced = sorted(set(unknown) & _MEASUREMENT_FIELDS)
    if field == "session contract" and misplaced:
        names = ", ".join(misplaced)
        raise ValueError(
            f"{names} must be nested under measurement (for example, "
            f"measurement.{misplaced[0]}); do not place measurement fields at the "
            "contract root"
        )
    raise ValueError(f"{field} contains unknown fields: {', '.join(unknown)}")


def _normalize_constraints(values: tuple[str, ...]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = " ".join(value.split())
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


def _relative_path(root: Path, value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty relative path")
    normalized = value.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts or normalized in {".", ""}:
        raise ValueError(f"{field} must stay inside the project: {value}")
    resolved = (root / normalized).resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{field} escapes the project: {value}") from error
    return str(pure)


def _relative_root(root: Path, value: object, field: str) -> str:
    if value == ".":
        return "."
    return _relative_path(root, value, field)


def _command(root: Path, value: object, field: str) -> CommandSpec:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a command object")
    _reject_unknown_fields(value, _COMMAND_FIELDS, field)
    raw_argv = value.get("argv")
    if not isinstance(raw_argv, list) or not raw_argv:
        raise ValueError(f"{field}.argv must be a non-empty list")
    if not all(isinstance(item, str) and item for item in raw_argv):
        raise ValueError(f"{field}.argv entries must be non-empty strings")
    argv = tuple(raw_argv)
    invalid = next((item for item in argv if item in _SHELL_OPERATORS), None)
    if invalid is not None:
        raise ValueError(
            f"{field} contains shell operator {invalid!r}; provide argv without a shell"
        )
    executable = Path(argv[0]).name.lower()
    if executable in _DESTRUCTIVE_PROGRAMS:
        raise ValueError(
            f"{field} may not perform cleanup; declare reset_paths so Eleos can validate it"
        )
    if executable in {"sh", "bash", "zsh", "cmd", "powershell", "pwsh"}:
        script = " ".join(argv[1:]).lower()
        if any(f"{name} " in f" {script} " for name in _DESTRUCTIVE_PROGRAMS):
            raise ValueError(
                f"{field} contains destructive shell cleanup; use reset_paths"
            )
    if "/" not in argv[0] and "\\" not in argv[0] and shutil.which(argv[0]) is None:
        raise ValueError(
            f"{field}.argv[0] cannot be resolved on PATH: {argv[0]!r}; inspect the "
            "environment and submit an available executable"
        )
    executable_path = Path(argv[0]).expanduser()
    if executable_path.is_absolute():
        resolved_executable = executable_path.resolve(strict=False)
        try:
            resolved_executable.relative_to(root)
        except ValueError:
            if not resolved_executable.is_file():
                raise ValueError(
                    f"{field}.argv[0] external executable does not exist: "
                    f"{argv[0]!r}; use list_files on its parent directory or search "
                    "an accessible absolute path before resubmitting"
                )

    cwd = value.get("cwd", ".")
    if cwd == ".":
        normalized_cwd = "."
    else:
        normalized_cwd = _relative_path(root, cwd, f"{field}.cwd")
    timeout = value.get("timeout_s", 300.0)
    if not isinstance(timeout, (int, float)) or not 0 < float(timeout) <= 86400:
        raise ValueError(f"{field}.timeout_s must be between 0 and 86400")
    raw_env = value.get("env", {})
    if not isinstance(raw_env, dict) or not all(
        isinstance(key, str) and isinstance(item, str)
        for key, item in raw_env.items()
    ):
        raise ValueError(f"{field}.env must map strings to strings")
    label = value.get("label", field)
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{field}.label must be a non-empty string")
    stdin = value.get("stdin")
    if stdin is not None and not isinstance(stdin, str):
        raise ValueError(f"{field}.stdin must be a string or null")
    return CommandSpec(
        argv=argv,
        cwd=normalized_cwd,
        env=tuple(sorted(raw_env.items())),
        timeout_s=float(timeout),
        label=label.strip(),
        stdin=stdin,
    )


def parse_command_spec(root: Path, value: object, field: str = "command") -> CommandSpec:
    """Parse one command with the exact rules used by SessionContract."""
    return _command(root.resolve(), value, field)


def _commands(root: Path, value: object, field: str) -> tuple[CommandSpec, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return tuple(_command(root, item, f"{field}[{index}]") for index, item in enumerate(value))


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return tuple(value)


def _integer_tuple(value: object, field: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError(f"{field} must be a non-empty list of integers")
    return tuple(value)


def _regex_tuple(value: object, field: str) -> tuple[str, ...]:
    patterns = _string_tuple(value, field)
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"{field} contains invalid regex {pattern!r}: {error}") from error
    return patterns


def parse_result_assertions(value: object, field: str) -> ResultAssertions:
    if value is None:
        return ResultAssertions()
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an assertion object")
    _reject_unknown_fields(value, _ASSERTION_FIELDS, field)
    return ResultAssertions(
        stdout_contains=_string_tuple(value.get("stdout_contains", []), f"{field}.stdout_contains"),
        stderr_contains=_string_tuple(value.get("stderr_contains", []), f"{field}.stderr_contains"),
        stdout_regex=_regex_tuple(value.get("stdout_regex", []), f"{field}.stdout_regex"),
        stderr_regex=_regex_tuple(value.get("stderr_regex", []), f"{field}.stderr_regex"),
    )


def parse_observable_path(root: Path, value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty literal path")
    if any(character in value for character in "*?[]"):
        raise ValueError(f"{field} must be a literal file or directory path, not a glob")
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate.resolve(strict=False))
    return _relative_path(root, value, field)


@dataclass(frozen=True)
class SessionContract:
    """Executable, immutable contract produced by Init and consumed by the harness."""

    plan: ExecutionPlan
    mode: OptimizationMode
    objective: str
    goal: SessionGoal = SessionGoal.OPTIMIZE
    modifiable_roots: tuple[str, ...] = (".",)
    constraints: tuple[str, ...] = ()
    workload: str | None = None
    rationale: str = ""
    title: str = ""

    def as_dict(self) -> dict[str, object]:
        """Return the canonical schema accepted by :meth:`from_dict`."""
        measurement = self.plan.measurement_plan
        return {
            "title": self.title,
            "target": self.plan.target,
            "project_type": self.plan.metadata.get("project_type", "unspecified"),
            "mode": self.mode.value,
            "goal": self.goal.value,
            "objective": self.objective,
            "workload": self.workload,
            "modifiable_roots": list(self.modifiable_roots),
            "constraints": list(self.constraints),
            "build_inputs": list(self.plan.build_inputs),
            "artifacts": list(self.plan.artifacts),
            "measurement": measurement.as_dict(),
            "validation_steps": [
                step.as_dict() for step in self.plan.validation_plan.steps
            ],
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, root: Path, value: object) -> "SessionContract":
        if not isinstance(value, dict):
            raise ValueError("session contract must be an object")
        _reject_unknown_fields(value, _CONTRACT_FIELDS, "session contract")
        root = root.resolve()
        target = value.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target must be a non-empty string")
        objective = value.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be a non-empty string")
        raw_title = value.get("title", "")
        if not isinstance(raw_title, str):
            raise ValueError("title must be a string")
        title = " ".join(raw_title.split())
        if len(title) > 80:
            raise ValueError("title must be at most 80 characters")
        try:
            mode = OptimizationMode(str(value.get("mode", "runtime")).lower())
        except ValueError as error:
            raise ValueError("mode must be runtime or build") from error
        try:
            goal = SessionGoal(str(value.get("goal", "optimize")).lower())
        except ValueError as error:
            raise ValueError("goal must be optimize or repair") from error
        project_type = value.get("project_type")
        if not isinstance(project_type, str) or not project_type.strip():
            raise ValueError("project_type must be a non-empty descriptive label")

        raw_constraints = value.get("constraints", [])
        if not isinstance(raw_constraints, list) or not all(
            isinstance(item, str) for item in raw_constraints
        ):
            raise ValueError("constraints must be a list of strings")
        raw_modifiable_roots = value.get("modifiable_roots")
        if not isinstance(raw_modifiable_roots, list) or not raw_modifiable_roots:
            raise ValueError("modifiable_roots must be a non-empty list")
        modifiable_roots = tuple(dict.fromkeys(
            _relative_root(root, item, "modifiable_roots")
            for item in raw_modifiable_roots
        ))
        raw_workload = value.get("workload")
        workload = raw_workload if isinstance(raw_workload, str) and raw_workload else None

        build_inputs = tuple(
            _relative_path(root, item, "build_inputs")
            for item in value.get("build_inputs", [])
        )
        artifacts = tuple(
            _relative_path(root, item, "artifacts")
            for item in value.get("artifacts", [])
        )

        raw_validation = value.get("validation_steps", [])
        if not isinstance(raw_validation, list):
            raise ValueError("validation_steps must be a list")
        steps: list[ValidationStep] = []
        for index, item in enumerate(raw_validation):
            if not isinstance(item, dict):
                raise ValueError(f"validation_steps[{index}] must be an object")
            _reject_unknown_fields(
                item,
                {
                    "command", "purpose", "required", "allowed_exit_codes",
                    "stdout_contains", "stderr_contains", "stdout_regex", "stderr_regex",
                },
                f"validation_steps[{index}]",
            )
            command = _command(
                root, item.get("command"), f"validation_steps[{index}].command"
            )
            steps.append(ValidationStep(
                command=command,
                purpose=str(item.get("purpose") or command.label),
                required=bool(item.get("required", True)),
                allowed_exit_codes=_integer_tuple(
                    item.get("allowed_exit_codes", [0]),
                    f"validation_steps[{index}].allowed_exit_codes",
                ),
                stdout_contains=_string_tuple(
                    item.get("stdout_contains", []),
                    f"validation_steps[{index}].stdout_contains",
                ),
                stderr_contains=_string_tuple(
                    item.get("stderr_contains", []),
                    f"validation_steps[{index}].stderr_contains",
                ),
                stdout_regex=_regex_tuple(
                    item.get("stdout_regex", []),
                    f"validation_steps[{index}].stdout_regex",
                ),
                stderr_regex=_regex_tuple(
                    item.get("stderr_regex", []),
                    f"validation_steps[{index}].stderr_regex",
                ),
            ))
        validation = ValidationPlan(
            steps=tuple(steps),
            source="llm-init",
            confirmation="init-validated session contract",
        )

        raw_measurement = value.get("measurement")
        if not isinstance(raw_measurement, dict):
            raise ValueError("measurement must be an object")
        _reject_unknown_fields(raw_measurement, _MEASUREMENT_FIELDS, "measurement")
        reset_paths = tuple(
            _relative_path(root, item, "measurement.reset_paths")
            for item in raw_measurement.get("reset_paths", [])
        )
        for path in reset_paths:
            parts = PurePosixPath(path).parts
            if len(parts) < 3 or parts[0] != ".eleos" or parts[1] not in {
                "build", "measurements"
            }:
                raise ValueError(
                    "measurement reset_paths must be dedicated directories under "
                    ".eleos/build/... or .eleos/measurements/..."
                )
        timed = _commands(
            root, raw_measurement.get("timed_commands"), "measurement.timed_commands"
        )
        if not timed:
            raise ValueError("measurement.timed_commands must be a non-empty list")
        prepare = _commands(
            root, raw_measurement.get("prepare_commands", []),
            "measurement.prepare_commands",
        )
        observations = _commands(
            root, raw_measurement.get("observation_commands", []),
            "measurement.observation_commands",
        )
        metric_value = raw_measurement.get("metric_command")
        metric_command = (
            _command(root, metric_value, "measurement.metric_command")
            if metric_value is not None else None
        )
        output_value = raw_measurement.get("output_command")
        output_command = (
            _command(root, output_value, "measurement.output_command")
            if output_value is not None else None
        )
        output_command_input = raw_measurement.get("output_command_input")
        if output_command_input not in {
            None, "timed_stdout", "timed_stderr", "timed_combined"
        }:
            raise ValueError(
                "measurement.output_command_input must be timed_stdout, "
                "timed_stderr, timed_combined, or null"
            )
        if output_command_input is not None and output_command is None:
            raise ValueError(
                "measurement.output_command_input requires output_command"
            )
        if (
            output_command_input is not None
            and output_command is not None
            and output_command.stdin is not None
        ):
            raise ValueError(
                "measurement.output_command may not declare stdin when "
                "output_command_input routes the current timed result"
            )
        completion_assertions = parse_result_assertions(
            raw_measurement.get("completion_assertions"),
            "measurement.completion_assertions",
        )
        raw_fresh_output_paths = raw_measurement.get("fresh_output_paths", [])
        if not isinstance(raw_fresh_output_paths, list):
            raise ValueError("measurement.fresh_output_paths must be a list")
        fresh_output_paths = tuple(dict.fromkeys(
            parse_observable_path(root, item, f"measurement.fresh_output_paths[{index}]")
            for index, item in enumerate(raw_fresh_output_paths)
        ))
        if goal is SessionGoal.REPAIR and not (
            completion_assertions.active or fresh_output_paths
        ):
            raise ValueError(
                "repair measurement requires completion_assertions or "
                "fresh_output_paths so preflight can prove the timed command reached "
                "the target failure stage"
            )
        if (
            goal is SessionGoal.REPAIR
            and output_command is not None
            and not fresh_output_paths
            and output_command_input is None
        ):
            raise ValueError(
                "repair measurement.output_command requires fresh_output_paths; an "
                "independent probe must use fresh current-sample files or declare "
                "output_command_input from the current timed result"
            )
        evidence_value = raw_measurement.get("evidence", [])
        if not isinstance(evidence_value, list) or not all(
            isinstance(item, str) for item in evidence_value
        ):
            raise ValueError("measurement.evidence must be a list of strings")
        repeats = raw_measurement.get("suggested_repeats", 0)
        if not isinstance(repeats, int):
            raise ValueError("measurement.suggested_repeats must be an integer")
        measurement = MeasurementPlan(
            timed_commands=timed,
            reset_paths=reset_paths,
            prepare_commands=prepare,
            observation_commands=observations,
            metric_command=metric_command,
            output_command=output_command,
            output_command_input=output_command_input,
            completion_assertions=completion_assertions,
            fresh_output_paths=fresh_output_paths,
            suggested_repeats=repeats,
            description=str(raw_measurement.get("description") or "target wall time"),
            evidence=tuple(evidence_value),
        )

        rationale = value.get("rationale", "")
        if not isinstance(rationale, str):
            raise ValueError("rationale must be a string")
        plan = ExecutionPlan(
            target=target.strip(),
            run=output_command or timed[-1],
            measurement_plan=measurement,
            validation_plan=validation,
            source_files=(),
            build_inputs=tuple(dict.fromkeys(build_inputs)),
            artifacts=tuple(dict.fromkeys(artifacts)),
            metadata={
                "project_type": project_type.strip(),
                "session_title": title,
                "contract_comment": rationale.strip(),
                "session_goal": goal.value,
            },
        )
        return cls(
            plan=plan,
            mode=mode,
            objective=objective.strip(),
            goal=goal,
            modifiable_roots=modifiable_roots,
            constraints=_normalize_constraints(tuple(raw_constraints)),
            workload=workload,
            rationale=rationale.strip(),
            title=title,
        )

    def summary(self) -> str:
        validation = self.plan.validation_plan
        return (
            f"title={self.title or '(automatic)'}; target={self.plan.target}; "
            f"goal={self.goal.value}; mode={self.mode.value}; "
            f"objective={self.objective}; timed_commands="
            f"{len(self.plan.measurement_plan.timed_commands)}; "
            f"validation_steps={len(validation.steps)}; "
            f"reset_paths={len(self.plan.measurement_plan.reset_paths)}"
        )


# Compatibility for integrations that imported the old name.
SessionDetector = SessionContract
