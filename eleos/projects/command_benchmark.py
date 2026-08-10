"""Build-system-neutral interpreter for model-authored measurement plans."""

from __future__ import annotations

import asyncio
from collections import deque
import json
import math
import os
import re
import shutil
import stat
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Callable

from eleos.projects.models import CommandSpec, ExecutionPlan, ResultAssertions
from eleos.core.session_artifacts import redact_sensitive_text
from eleos.shell.runner import RunConfig, RunResult, Runner, run_repeated_operation


class CommandBenchmark:
    """Execute reset, preparation, timed, and output phases for one sample."""

    def __init__(
        self,
        root: Path,
        plan_getter: Callable[[], ExecutionPlan],
        runner: Runner,
        run_config: Callable[[CommandSpec], RunConfig],
    ) -> None:
        self.root = root.resolve()
        self._plan_getter = plan_getter
        self.runner = runner
        self._run_config = run_config
        self._trial_timeout_s: float | None = None

    def set_trial_timeout(self, timeout_s: float | None) -> None:
        """Cap candidate commands while preserving untimed preparation timeouts."""
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("trial timeout must be positive")
        self._trial_timeout_s = timeout_s

    def _trial_run_config(self, command: CommandSpec) -> RunConfig:
        config = self._run_config(command)
        if self._trial_timeout_s is None:
            return config
        return replace(
            config, timeout_s=min(config.timeout_s, self._trial_timeout_s)
        )

    async def run(self, repeat: int = 1) -> RunResult:
        return await run_repeated_operation(self._run_once, repeat=repeat)

    async def run_preparation(self) -> RunResult:
        """Execute reset and preparation without entering the measured workload."""
        plan = self._plan_getter()
        measurement = plan.measurement_plan
        execution_records: list[str] = []
        elapsed = 0.0

        for raw_path in measurement.reset_paths:
            path = self._validated_reset_path(raw_path)
            await asyncio.to_thread(self._remove_reset_path, path)

        diagnostics: list[str] = []
        for command in measurement.prepare_commands:
            result = await self.runner.run(self._run_config(command))
            execution_records.append(
                self._execution_record("preparation-rebuild-probe", command, result)
            )
            elapsed += result.wall_time_s
            if result.exit_code != 0 or result.timed_out:
                failure = (
                    f"[preparation-rebuild-probe: {command.label}] "
                    f"exit={result.exit_code} timed_out={result.timed_out}\n"
                    f"{self._command_context(command)}\n"
                    f"stdout:\n{result.stdout}\n"
                    f"stderr:\n{result.stderr}\n"
                )
                return replace(
                    result,
                    stdout="",
                    stderr="".join(diagnostics) + failure,
                    wall_time_s=elapsed,
                    failure_phase="preparation",
                    execution_log=redact_sensitive_text(
                        "".join(execution_records)
                    ),
                )
            diagnostics.append(result.stderr)

        return RunResult(
            stdout="",
            stderr="".join(diagnostics),
            exit_code=0,
            wall_time_s=elapsed,
            execution_log=redact_sensitive_text("".join(execution_records)),
        )

    async def _run_once(self) -> RunResult:
        plan = self._plan_getter()
        measurement = plan.measurement_plan
        if measurement is None:
            raise ValueError("CommandBenchmark requires a MeasurementPlan")
        repair_goal = plan.metadata.get("session_goal") == "repair"
        execution_records: list[str] = []

        def record(phase: str, command: CommandSpec, result: RunResult) -> None:
            execution_records.append(
                self._execution_record(phase, command, result)
            )

        def finish(result: RunResult) -> RunResult:
            return replace(
                result,
                execution_log=redact_sensitive_text("".join(execution_records)),
            )

        for raw_path in measurement.reset_paths:
            path = self._validated_reset_path(raw_path)
            await asyncio.to_thread(self._remove_reset_path, path)

        diagnostics: list[str] = []
        for command in measurement.prepare_commands:
            result = await self.runner.run(self._run_config(command))
            record("preparation", command, result)
            if result.exit_code != 0 or result.timed_out:
                failure = (
                    f"[preparation: {command.label}] exit={result.exit_code} "
                    f"timed_out={result.timed_out}\n"
                    f"{self._command_context(command)}\n"
                    f"stdout:\n{result.stdout}\n"
                    f"stderr:\n{result.stderr}\n"
                )
                return finish(replace(
                    result,
                    stdout="",
                    stderr="".join(diagnostics) + failure,
                    failure_phase="preparation",
                ))
            diagnostics.append(result.stderr)

        freshness_before: dict[str, dict[str, tuple[object, ...]]] = {}
        if measurement.fresh_output_paths:
            try:
                freshness_before = await asyncio.to_thread(
                    self._snapshot_output_paths, measurement.fresh_output_paths
                )
            except OSError as error:
                return finish(RunResult(
                    stdout="",
                    stderr=f"[output freshness] snapshot failed: {type(error).__name__}: {error}",
                    exit_code=86,
                    wall_time_s=0.0,
                    external_wall_time_s=0.0,
                    failure_phase="output",
                ))

        elapsed = 0.0
        last_timed: RunResult | None = None
        timed_failure: RunResult | None = None
        for command in measurement.timed_commands:
            result = await self.runner.run(self._trial_run_config(command))
            record("timed", command, result)
            last_timed = result
            elapsed += result.wall_time_s
            diagnostics.append(result.stderr)
            if result.timed_out or (result.exit_code != 0 and not repair_goal):
                failure = (
                    f"[timed: {command.label}] exit={result.exit_code} "
                    f"timed_out={result.timed_out}\n"
                    f"{self._command_context(command)}\n"
                    f"stdout:\n{result.stdout}\n"
                    f"stderr:\n{result.stderr}\n"
                )
                return finish(replace(
                    result,
                    stdout="",
                    stderr="".join(diagnostics[:-1]) + failure,
                    wall_time_s=elapsed,
                    external_wall_time_s=elapsed,
                    failure_phase="timed",
                ))
            if result.exit_code != 0:
                assertion_failures = result_assertion_failures(
                    measurement.completion_assertions, result
                )
                if assertion_failures:
                    return finish(replace(
                        result,
                        stdout="",
                        stderr=(
                            "[repair completion evidence failed]\n"
                            + self._completion_failure_diagnostic(
                                command, result, assertion_failures
                            )
                        ),
                        wall_time_s=elapsed,
                        external_wall_time_s=elapsed,
                        exit_code=86,
                        failure_phase="completion",
                    ))
                timed_failure = result
                diagnostics.append(
                    f"[repair reproducer: {command.label}] observed exit "
                    f"{result.exit_code}\n{self._command_context(command)}\n"
                )
                break
        assert last_timed is not None

        # In a repair contract these assertions qualify a nonzero reproducer as
        # reaching the requested failure stage. A repaired exit-zero candidate must
        # be allowed to remove that failure symptom; its correctness is established
        # by exact baseline output, fresh outputs, artifacts, and validation.
        if timed_failure is None and not repair_goal:
            assertion_failures = result_assertion_failures(
                measurement.completion_assertions, last_timed
            )
            if assertion_failures:
                return finish(replace(
                    last_timed,
                    stdout="",
                    stderr=self._completion_failure_diagnostic(
                        measurement.timed_commands[-1],
                        last_timed,
                        assertion_failures,
                    ),
                    wall_time_s=elapsed,
                    external_wall_time_s=elapsed,
                    exit_code=86,
                    failure_phase="completion",
                ))

        if measurement.fresh_output_paths:
            try:
                freshness_after = await asyncio.to_thread(
                    self._snapshot_output_paths, measurement.fresh_output_paths
                )
            except OSError as error:
                freshness_after = {}
                freshness_error = f"{type(error).__name__}: {error}"
            else:
                freshness_error = ""
            changed = self._changed_output_entries(freshness_before, freshness_after)
            if freshness_error or not changed:
                prefix = "[repair evidence probe failed]\n" if timed_failure else ""
                detail = (
                    f"snapshot failed: {freshness_error}"
                    if freshness_error
                    else "none of the declared output files were created or changed"
                )
                return finish(RunResult(
                    stdout="",
                    stderr=(
                        prefix
                        + "".join(diagnostics)
                        + f"[output freshness] {detail}; declared paths: "
                        + ", ".join(measurement.fresh_output_paths)
                    ),
                    exit_code=86,
                    wall_time_s=elapsed,
                    external_wall_time_s=elapsed,
                    failure_phase="output",
                ))
            diagnostics.append(
                "[output freshness] created or changed: "
                + ", ".join(changed[:20])
                + (" ..." if len(changed) > 20 else "")
                + "\n"
            )

        missing = [
            artifact for artifact in plan.artifacts
            if not (self.root / artifact).exists()
        ]
        if missing:
            prefix = "[repair evidence probe failed]\n" if timed_failure else ""
            return finish(RunResult(
                stdout="",
                stderr=(
                    prefix
                    + "Measured commands completed but expected artifacts are missing: "
                    + ", ".join(missing)
                ),
                exit_code=86,
                wall_time_s=elapsed,
                external_wall_time_s=elapsed,
                failure_phase="artifact",
            ))

        metric_s = elapsed
        if measurement.metric_command is not None:
            command = measurement.metric_command
            metric = await self.runner.run(self._trial_run_config(command))
            record("metric", command, metric)
            diagnostics.append(metric.stderr)
            if metric.exit_code != 0 or metric.timed_out:
                failure = (
                    f"[metric: {command.label}] exit={metric.exit_code} "
                    f"timed_out={metric.timed_out}\n"
                    f"{self._command_context(command)}\n"
                    f"stdout:\n{metric.stdout}\n"
                    f"stderr:\n{metric.stderr}\n"
                )
                prefix = (
                    "[repair evidence probe failed]\n"
                    if timed_failure is not None else ""
                )
                return finish(replace(
                    metric,
                    stdout="",
                    stderr=prefix + "".join(diagnostics[:-1]) + failure,
                    exit_code=86 if timed_failure is not None else metric.exit_code,
                    wall_time_s=elapsed,
                    external_wall_time_s=elapsed,
                    failure_phase="metric",
                ))
            value = metric.stdout.strip()
            if re.fullmatch(
                r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
                value,
            ) is None:
                return finish(RunResult(
                    stdout="",
                    stderr=(
                        ("[repair evidence probe failed]\n" if timed_failure else "")
                        + "".join(diagnostics)
                        + f"[metric: {command.label}] expected exactly one numeric "
                        f"value on stdout, got {value[:500]!r}"
                    ),
                    exit_code=86,
                    wall_time_s=elapsed,
                    external_wall_time_s=elapsed,
                    failure_phase="metric",
                ))
            metric_s = float(value)
            if not math.isfinite(metric_s) or metric_s <= 0:
                return finish(RunResult(
                    stdout="",
                    stderr=(
                        ("[repair evidence probe failed]\n" if timed_failure else "")
                        + "".join(diagnostics)
                        + f"[metric: {command.label}] metric must be finite and "
                        f"positive, got {value!r}"
                    ),
                    exit_code=86,
                    wall_time_s=elapsed,
                    external_wall_time_s=elapsed,
                    failure_phase="metric",
                ))

        if measurement.output_command is None:
            return finish(replace(
                timed_failure or last_timed,
                stderr="".join(diagnostics),
                wall_time_s=metric_s,
                external_wall_time_s=elapsed,
                failure_phase="timed" if timed_failure is not None else None,
            ))

        output_command = measurement.output_command
        if measurement.output_command_input is not None:
            timed_result = timed_failure or last_timed
            routed_input = {
                "timed_stdout": timed_result.stdout,
                "timed_stderr": timed_result.stderr,
                "timed_combined": timed_result.stdout + timed_result.stderr,
            }[measurement.output_command_input]
            output_command = replace(output_command, stdin=routed_input)
        output = await self.runner.run(self._trial_run_config(output_command))
        record("output", measurement.output_command, output)
        if output.exit_code != 0 or output.timed_out:
            failure = (
                f"[output: {measurement.output_command.label}] "
                f"exit={output.exit_code} timed_out={output.timed_out}\n"
                f"{self._command_context(measurement.output_command)}\n"
                f"stdout:\n{output.stdout}\n"
                f"stderr:\n{output.stderr}\n"
            )
            return finish(replace(
                output,
                stdout="",
                stderr=(
                    ("[repair evidence probe failed]\n" if timed_failure else "")
                    + "".join(diagnostics)
                    + failure
                ),
                exit_code=86 if timed_failure is not None else output.exit_code,
                wall_time_s=metric_s,
                external_wall_time_s=elapsed,
                failure_phase="output",
            ))
        if timed_failure is not None:
            return finish(replace(
                output,
                exit_code=timed_failure.exit_code,
                stderr="".join(diagnostics) + output.stderr,
                wall_time_s=metric_s,
                external_wall_time_s=elapsed,
                failure_phase="timed",
            ))
        return finish(replace(
            output,
            stderr="".join(diagnostics) + output.stderr,
            wall_time_s=metric_s,
            external_wall_time_s=elapsed,
        ))

    def _validated_reset_path(self, raw_path: str) -> Path:
        relative = PurePosixPath(raw_path.replace("\\", "/"))
        parts = relative.parts
        if (
            relative.is_absolute()
            or ".." in parts
            or len(parts) < 3
            or parts[0] != ".eleos"
            or parts[1] not in {"build", "measurements"}
        ):
            raise ValueError(
                "Refusing reset outside .eleos/build/... or .eleos/measurements/..."
            )

        path = self.root.joinpath(*parts)
        owned_root = self.root / parts[0] / parts[1]
        try:
            resolved_owned_root = owned_root.resolve(strict=False)
            resolved_owned_root.relative_to(self.root)
            path.parent.resolve(strict=False).relative_to(resolved_owned_root)
        except ValueError as error:
            raise ValueError(
                f"Reset path escapes Eleos-owned storage: {raw_path}"
            ) from error
        return path

    @staticmethod
    def _command_context(command: CommandSpec) -> str:
        context = (
            "argv=" + json.dumps(command.argv, ensure_ascii=False)
            + f" cwd={command.cwd!r}"
        )
        if command.stdin is not None:
            bounded_stdin = (
                command.stdin
                if len(command.stdin) <= 4_000
                else command.stdin[:2_000]
                + "\n...[stdin compacted]...\n"
                + command.stdin[-2_000:]
            )
            context += " stdin=" + json.dumps(bounded_stdin, ensure_ascii=False)
        return redact_sensitive_text(context)

    def _execution_record(
        self,
        phase: str,
        command: CommandSpec,
        result: RunResult,
    ) -> str:
        stdout = result.stdout
        stderr = result.stderr
        return (
            f"===== {phase}: {command.label} =====\n"
            f"exit_code={result.exit_code} timed_out={result.timed_out} "
            f"wall_time_s={result.wall_time_s:.6f}\n"
            f"{self._command_context(command)}\n"
            f"--- stdout ---\n{stdout}"
            + ("\n" if stdout and not stdout.endswith("\n") else "")
            + f"--- stderr ---\n{stderr}"
            + ("\n" if stderr and not stderr.endswith("\n") else "")
        )

    def _completion_failure_diagnostic(
        self,
        command: CommandSpec,
        result: RunResult,
        failures: list[str],
    ) -> str:
        return (
            f"[timed completion: {command.label}] "
            + "; ".join(failures)
            + "\n"
            + self._command_context(command)
            + f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}\n"
        )

    def _snapshot_output_paths(
        self,
        raw_paths: tuple[str, ...],
    ) -> dict[str, dict[str, tuple[object, ...]]]:
        snapshots: dict[str, dict[str, tuple[object, ...]]] = {}
        max_entries = 20_000
        for raw_path in raw_paths:
            root = Path(raw_path)
            if not root.is_absolute():
                root = self.root / root
            entries: dict[str, tuple[object, ...]] = {}
            if not root.exists() and not root.is_symlink():
                snapshots[raw_path] = entries
                continue
            pending: deque[tuple[Path, str]] = deque(((root, "."),))
            scanned_entries = 0
            while pending:
                path, relative = pending.popleft()
                scanned_entries += 1
                if scanned_entries > max_entries:
                    raise OSError(
                        f"output path {raw_path!r} exceeds the {max_entries}-entry "
                        "freshness snapshot limit; declare a narrower path"
                    )
                stat_result = path.lstat()
                if path.is_symlink():
                    entries[relative] = ("symlink", os.readlink(path))
                elif path.is_file():
                    entries[relative] = (
                        "file", stat_result.st_size, stat_result.st_mtime_ns
                    )
                elif path.is_dir():
                    with os.scandir(path) as iterator:
                        children = sorted(iterator, key=lambda item: item.name)
                    for child in children:
                        child_relative = (
                            child.name if relative == "." else f"{relative}/{child.name}"
                        )
                        pending.append((Path(child.path), child_relative))
            snapshots[raw_path] = entries
        return snapshots

    @staticmethod
    def _changed_output_entries(
        before: dict[str, dict[str, tuple[object, ...]]],
        after: dict[str, dict[str, tuple[object, ...]]],
    ) -> list[str]:
        changed: list[str] = []
        for root, entries in after.items():
            previous = before.get(root, {})
            for relative, fingerprint in entries.items():
                if previous.get(relative) != fingerprint:
                    changed.append(root if relative == "." else f"{root}/{relative}")
        return changed

    @staticmethod
    def _remove_reset_path(path: Path) -> None:
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return
        if stat.S_ISDIR(mode):
            shutil.rmtree(path)
        else:
            path.unlink()


def result_assertion_failures(
    assertions: ResultAssertions, result: RunResult
) -> list[str]:
    """Return generic assertion failures without changing the process result."""
    failures: list[str] = []
    for value in assertions.stdout_contains:
        if value not in result.stdout:
            failures.append(f"stdout does not contain {value!r}")
    for value in assertions.stderr_contains:
        if value not in result.stderr:
            failures.append(f"stderr does not contain {value!r}")
    for pattern in assertions.stdout_regex:
        if re.search(pattern, result.stdout, re.MULTILINE) is None:
            failures.append(f"stdout does not match /{pattern}/")
    for pattern in assertions.stderr_regex:
        if re.search(pattern, result.stderr, re.MULTILINE) is None:
            failures.append(f"stderr does not match /{pattern}/")
    return failures
