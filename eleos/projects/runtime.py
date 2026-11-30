"""Backend-free execution of an init-confirmed session contract."""

from __future__ import annotations

import os
import re
from dataclasses import replace
from pathlib import Path

from eleos.cache import PersistentCache, project_digest
from eleos.messages import ProfileData
from eleos.projects.command_benchmark import CommandBenchmark
from eleos.projects.models import CommandSpec, DiscoveryReport, ValidationStep
from eleos.shell.runner import RunConfig, RunResult, Runner


def command_run_config(root: Path, command: CommandSpec) -> RunConfig:
    """Translate a contract CommandSpec exactly as every runtime phase does."""
    root = root.resolve()
    cwd = (root / command.cwd).resolve(strict=False)
    try:
        cwd.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Command cwd escapes project: {command.cwd}") from error
    env = os.environ.copy()
    env.update(dict(command.env))
    return RunConfig(
        command=list(command.argv),
        cwd=str(cwd),
        timeout_s=command.timeout_s,
        env=env,
        stdin=command.stdin,
    )


class ProjectRuntime:
    """Interpret commands and assertions without knowing the project type."""

    def __init__(
        self,
        report: DiscoveryReport,
        runner: Runner | None = None,
        cache: PersistentCache | None = None,
        **_ignored: object,
    ) -> None:
        self.report = report
        self.plan = report.plan
        self.root = report.project_root
        self.runner = runner or Runner()
        self.cache = cache or PersistentCache(self.root / ".eleos" / "cache")
        self._dynamic_inputs: set[str] = set()
        self._benchmark = CommandBenchmark(
            self.root, lambda: self.plan, self.runner, self._run_config
        )

    @property
    def input_digest(self) -> str:
        tracked = self.plan.build_inputs or self.plan.source_files
        return project_digest(self.root, (*tracked, *sorted(self._dynamic_inputs)))

    def add_dynamic_input(self, path: str) -> None:
        resolved = (self.root / path).resolve(strict=False)
        try:
            relative = resolved.relative_to(self.root)
        except ValueError as error:
            raise ValueError(f"Dynamic input escapes project directory: {path}") from error
        self._dynamic_inputs.add(str(relative).replace(os.sep, "/"))

    def set_trial_timeout(self, timeout_s: float | None) -> None:
        """Lock the candidate-phase command timeout selected after preflight."""
        self._benchmark.set_trial_timeout(timeout_s)
        self._trial_timeout_s = timeout_s

    def _trial_run_config(self, command: CommandSpec) -> RunConfig:
        config = self._run_config(command)
        timeout_s = getattr(self, "_trial_timeout_s", None)
        if timeout_s is None:
            return config
        return replace(config, timeout_s=min(config.timeout_s, timeout_s))

    async def prepare(self) -> bool:
        """Compatibility-free no-op: preparation belongs to MeasurementPlan."""
        return False

    async def run(self, repeat: int = 1) -> RunResult:
        return await self._benchmark.run(repeat=max(1, repeat))

    async def run_preparation(self) -> RunResult:
        """Execute the declared reset and preparation phases without the workload."""
        return await self._benchmark.run_preparation()

    async def profile(self, top_n: int = 10, repeat: int = 1) -> tuple[ProfileData, bool]:
        del top_n, repeat
        commands = self.plan.measurement_plan.observation_commands
        if not commands:
            return ProfileData(
                hotspots=[],
                total_time_s=0.0,
                source="declared_observation",
                diagnostic="The session contract declared no observation commands.",
            ), False

        elapsed = 0.0
        output: list[str] = []
        for command in commands:
            result = await self.runner.run(self._trial_run_config(command))
            elapsed += result.wall_time_s
            output.append(
                f"[{command.label}] exit={result.exit_code}\n"
                f"{result.stdout}{result.stderr}"
            )
            if result.exit_code != 0 or result.timed_out:
                break
        return ProfileData(
            hotspots=[],
            total_time_s=elapsed,
            source="declared_observation",
            diagnostic="\n".join(output)[-12000:],
        ), False

    async def run_tests(
        self, *, required_only: bool = False
    ) -> list[tuple[CommandSpec, RunResult]]:
        """Run declared validation, optionally limiting it to acceptance checks.

        Optional steps are useful for baseline diagnostics and explicit recovery,
        but they should not add their cost to every candidate measurement.
        """
        results: list[tuple[CommandSpec, RunResult]] = []
        for step in self.plan.validation_plan.steps:
            if required_only and not step.required:
                continue
            result = await self.runner.run(self._trial_run_config(step.command))
            result = self._apply_assertions(step, result)
            results.append((step.command, result))
            if step.required and (result.exit_code != 0 or result.timed_out):
                break
        return results

    @staticmethod
    def _apply_assertions(step: ValidationStep, result: RunResult) -> RunResult:
        failures: list[str] = []
        if result.exit_code not in step.allowed_exit_codes:
            failures.append(
                f"exit code {result.exit_code} not in {list(step.allowed_exit_codes)}"
            )
        for value in step.stdout_contains:
            if value not in result.stdout:
                failures.append(f"stdout does not contain {value!r}")
        for value in step.stderr_contains:
            if value not in result.stderr:
                failures.append(f"stderr does not contain {value!r}")
        for pattern in step.stdout_regex:
            if re.search(pattern, result.stdout, re.MULTILINE) is None:
                failures.append(f"stdout does not match /{pattern}/")
        for pattern in step.stderr_regex:
            if re.search(pattern, result.stderr, re.MULTILINE) is None:
                failures.append(f"stderr does not match /{pattern}/")
        if not failures:
            return result
        diagnostic = "Eleos validation assertion failed: " + "; ".join(failures)
        return replace(
            result,
            exit_code=86,
            stderr=f"{result.stderr.rstrip()}\n{diagnostic}".lstrip(),
        )

    def _run_config(self, command: CommandSpec) -> RunConfig:
        return command_run_config(self.root, command)
