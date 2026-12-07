"""Platform diagnostic-tool discovery and evidence-only command execution."""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eleos.core.session_artifacts import (
    SessionArtifacts,
    credential_like_env_values,
    redact_sensitive_text,
    redact_sensitive_value,
)
from eleos.projects.command_benchmark import (
    changed_output_entries,
    result_assertion_failures,
    snapshot_output_paths,
)
from eleos.projects.models import CommandSpec, ResultAssertions
from eleos.projects.runtime import command_run_config
from eleos.projects.session_detector import (
    parse_command_spec,
    parse_observable_path,
    parse_result_assertions,
)
from eleos.shell.runner import RunConfig, RunResult, Runner


_INLINE_OUTPUT_CHARS = 2_000
_MAX_TIMEOUT_S = 7_200.0
_MAX_STDIN_CHARS = 1_000_000
_MAX_ARGV_ITEMS = 256
_MAX_ARG_CHARS = 131_072


@dataclass(frozen=True)
class DiagnosticStep:
    command: CommandSpec
    assertions: ResultAssertions
    fresh_output_paths: tuple[str, ...]

    @classmethod
    def parse(
        cls, root: Path, value: object, field: str, *, cwd: str = ".", timeout_s: float = 300.0,
    ) -> DiagnosticStep:
        if not isinstance(value, dict) or set(value) - {
            "command", "assertions", "fresh_output_paths",
        }:
            raise ValueError(f"{field} must contain a command and optional output checks")
        paths = value.get("fresh_output_paths", [])
        if not isinstance(paths, list):
            raise ValueError(f"{field}.fresh_output_paths must be an array")
        raw = value.get("command")
        if not isinstance(raw, dict):
            raise ValueError(f"{field}.command must contain argv")
        command = {"cwd": cwd, "timeout_s": timeout_s, **raw}
        directory = command["cwd"]
        if isinstance(directory, str) and Path(directory).is_absolute():
            try:
                command["cwd"] = Path(directory).resolve().relative_to(root.resolve()).as_posix()
            except ValueError as error:
                raise ValueError(f"{field}.command.cwd must stay inside the project") from error
        return cls(
            parse_command_spec(root, command, f"{field}.command"),
            parse_result_assertions(value.get("assertions"), f"{field}.assertions"),
            tuple(parse_observable_path(root, path, field) for path in paths),
        )

    @property
    def check_id(self) -> str:
        command = self.command.as_dict()
        command.pop("label")
        identity = {
            "command": command,
            "assertions": self.assertions.as_dict(),
            "fresh_output_paths": self.fresh_output_paths,
        }
        data = json.dumps(redact_sensitive_value(identity), sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class DiagnosticStepResult:
    check_id: str
    label: str
    status: str
    failures: tuple[str, ...] = ()
    exit_code: int | None = None
    timed_out: bool = False
    wall_time_s: float = 0.0
    execution_log: str | None = None
    stderr_tail: str = ""
    stdout_tail: str = ""
    generated_artifacts: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiagnosticToolSpec:
    """One known platform tool and the evidence it can collect."""

    name: str
    executables: tuple[str, ...]
    capabilities: tuple[str, ...]
    description: str


_WINDOWS_TOOLS = (
    DiagnosticToolSpec(
        "procdump",
        ("procdump64.exe", "procdump.exe"),
        ("crash_dump_capture", "process_observation"),
        "Capture process dumps on crashes, hangs, termination, or other triggers.",
    ),
    DiagnosticToolSpec(
        "cdb",
        ("cdb.exe",),
        ("dump_analysis", "native_stacktrace", "symbol_resolution"),
        "Analyze Windows dumps and emit debugger command output without a GUI.",
    ),
    DiagnosticToolSpec(
        "dumpbin",
        ("dumpbin.exe",),
        ("binary_inspection", "symbols", "imports_exports"),
        "Inspect PE/COFF binaries, symbols, imports, exports, and headers.",
    ),
    DiagnosticToolSpec(
        "gflags",
        ("gflags.exe",),
        ("runtime_diagnostics_configuration",),
        "Configure Windows debugging checks for later diagnostic executions.",
    ),
    DiagnosticToolSpec(
        "llvm-symbolizer",
        ("llvm-symbolizer.exe", "llvm-symbolizer"),
        ("symbol_resolution", "native_stacktrace"),
        "Resolve native addresses against available debug information.",
    ),
    DiagnosticToolSpec(
        "wpr",
        ("wpr.exe",),
        ("system_trace_capture",),
        "Capture Windows performance and event traces.",
    ),
)

_LINUX_TOOLS = (
    DiagnosticToolSpec(
        "gdb", ("gdb",),
        ("interactive_debugger", "dump_analysis", "native_stacktrace"),
        "Debug native processes and analyze core dumps.",
    ),
    DiagnosticToolSpec(
        "lldb", ("lldb",),
        ("interactive_debugger", "dump_analysis", "native_stacktrace"),
        "Debug native processes and analyze core dumps.",
    ),
    DiagnosticToolSpec(
        "coredumpctl", ("coredumpctl",),
        ("crash_dump_discovery", "dump_analysis"),
        "Find and extract systemd-managed process core dumps.",
    ),
    DiagnosticToolSpec(
        "eu-stack", ("eu-stack",),
        ("native_stacktrace", "dump_analysis"),
        "Print native stacks from processes or core dumps.",
    ),
    DiagnosticToolSpec(
        "addr2line", ("addr2line",),
        ("symbol_resolution",),
        "Resolve native addresses to source locations.",
    ),
    DiagnosticToolSpec(
        "llvm-symbolizer", ("llvm-symbolizer",),
        ("symbol_resolution", "native_stacktrace"),
        "Resolve native addresses against available debug information.",
    ),
    DiagnosticToolSpec(
        "strace", ("strace",),
        ("system_call_trace", "process_observation"),
        "Trace process system calls and signals.",
    ),
    DiagnosticToolSpec(
        "perf", ("perf",),
        ("sampling_profile", "process_observation"),
        "Collect Linux performance counters and sampled stacks.",
    ),
    DiagnosticToolSpec(
        "valgrind", ("valgrind",),
        ("memory_diagnostics", "process_observation"),
        "Detect memory errors and collect execution diagnostics.",
    ),
)

_MACOS_TOOLS = (
    DiagnosticToolSpec(
        "lldb", ("lldb",),
        ("interactive_debugger", "dump_analysis", "native_stacktrace"),
        "Debug native processes and analyze crash state.",
    ),
    DiagnosticToolSpec(
        "atos", ("atos",),
        ("symbol_resolution",),
        "Resolve macOS native addresses to symbols and source locations.",
    ),
    DiagnosticToolSpec(
        "sample", ("sample",),
        ("sampling_profile", "process_observation"),
        "Capture sampled stacks from a running process.",
    ),
    DiagnosticToolSpec(
        "xctrace", ("xctrace",),
        ("system_trace_capture", "sampling_profile"),
        "Record and export Instruments traces from the command line.",
    ),
    DiagnosticToolSpec(
        "leaks", ("leaks",),
        ("memory_diagnostics",),
        "Inspect a process for leaked allocations.",
    ),
)


def _platform_specs() -> tuple[DiagnosticToolSpec, ...]:
    if os.name == "nt":
        return _WINDOWS_TOOLS
    if sys.platform == "darwin":
        return _MACOS_TOOLS
    return _LINUX_TOOLS


def _windows_known_paths(executable: str) -> list[Path]:
    """Return bounded conventional SDK/toolchain locations without recursive scans."""
    if os.name != "nt":
        return []
    candidates: list[Path] = []
    program_files = [
        os.environ.get("ProgramFiles(x86)"),
        os.environ.get("ProgramFiles"),
    ]
    architecture = platform.machine().lower()
    debugger_arch = "arm64" if "arm" in architecture else "x64"
    for root_value in dict.fromkeys(value for value in program_files if value):
        root = Path(root_value)
        candidates.extend((
            root / "Windows Kits" / "10" / "Debuggers" / debugger_arch / executable,
            root / "Windows Kits" / "10" / "Debuggers" / "x86" / executable,
            root / "LLVM" / "bin" / executable,
        ))
        if executable.casefold() == "dumpbin.exe":
            vs_root = root / "Microsoft Visual Studio"
            if vs_root.is_dir():
                candidates.extend(sorted(
                    vs_root.glob(
                        f"*/*/VC/Tools/MSVC/*/bin/Hostx64/{debugger_arch}/dumpbin.exe"
                    ),
                    reverse=True,
                )[:3])
    return candidates


def _resolve_executable(executables: tuple[str, ...]) -> str | None:
    for executable in executables:
        discovered = shutil.which(executable)
        if discovered:
            return str(Path(discovered).resolve())
        for candidate in _windows_known_paths(executable):
            if candidate.is_file():
                return str(candidate.resolve())
    return None


def discover_diagnostic_tools() -> list[dict[str, Any]]:
    """Return a stable platform inventory; unavailable tools remain visible."""
    inventory: list[dict[str, Any]] = []
    for spec in _platform_specs():
        path = _resolve_executable(spec.executables)
        inventory.append({
            "name": spec.name,
            "available": path is not None,
            "path": path,
            "capabilities": list(spec.capabilities),
            "description": spec.description,
        })
    return inventory


def _bounded(value: str, limit: int = _INLINE_OUTPUT_CHARS) -> str:
    if len(value) <= limit:
        return value
    marker = f"\n...[{len(value) - limit} characters omitted; read full log]...\n"
    head = min(200, max(0, limit - len(marker)))
    tail = max(0, limit - len(marker) - head)
    return value[:head] + marker + (value[-tail:] if tail else "")


def _previews(stdout: str, stderr: str) -> tuple[str, str]:
    """Share one inline budget and favor the usually more useful stderr tail."""
    if not stdout:
        return "", _bounded(stderr)
    if not stderr:
        return _bounded(stdout), ""
    stderr_budget = 1_500
    return (
        _bounded(stdout, _INLINE_OUTPUT_CHARS - stderr_budget),
        _bounded(stderr, stderr_budget),
    )


class DiagnosticToolbox:
    """Discover and execute diagnostics without affecting candidate acceptance state."""

    def __init__(
        self,
        project_dir: Path,
        runtime: Any,
        session_artifacts: SessionArtifacts | None = None,
        runner: Runner | None = None,
    ) -> None:
        self._project_dir = project_dir.resolve()
        self._runtime = runtime
        self._artifacts = session_artifacts
        self._runner = runner or Runner()
        self._sequence = (
            session_artifacts.last_command_log_sequence("diagnostics", "diagnostic")
            if session_artifacts is not None else 0
        )
        self._inventory = discover_diagnostic_tools()

    @property
    def diagnostic_dir(self) -> Path:
        if self._artifacts is not None:
            path = self._artifacts.session_dir / "diagnostics"
        else:
            path = self._project_dir / ".eleos" / "diagnostics"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def list(self) -> str:
        return json.dumps({
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
            },
            "diagnostic_dir": str(self.diagnostic_dir),
            "tools": self._inventory,
            "diagnostic_only": True,
        }, indent=2, ensure_ascii=False)

    def prompt_summary(self) -> str:
        available = [tool for tool in self._inventory if tool["available"]]
        if available:
            lines = [
                f"- {tool['name']}: {', '.join(tool['capabilities'])} "
                f"({tool['path']})"
                for tool in available
            ]
        else:
            lines = [
                "- No known platform diagnostic executable was discovered; use minimal "
                "source instrumentation when dynamic localization is still needed."
            ]
        unavailable = [tool["name"] for tool in self._inventory if not tool["available"]]
        if unavailable:
            lines.append(f"- Known but unavailable: {', '.join(unavailable)}")
        lines.extend((
            "- Diagnostic artifacts are stored under the current session's "
            "`.eleos/sessions/<session-id>/diagnostics/` directory.",
            "- Call run_diagnostic(action=\"list\") for the full inventory. Results "
            "are diagnostic-only; only run_target establishes acceptance.",
        ))
        return "\n".join(lines)

    def inspect(self, name: str) -> str:
        key = name.casefold()
        for tool in self._inventory:
            if tool["name"].casefold() == key:
                return json.dumps({
                    **tool,
                    "diagnostic_dir": str(self.diagnostic_dir),
                    "execution_note": (
                        "Use action=run with args as an argv tail. No implicit shell is "
                        "used. Set observe_target=true only when the diagnostic process "
                        "must be running while the exact session target executes."
                    ),
                    "diagnostic_only": True,
                }, indent=2, ensure_ascii=False)
        return json.dumps({
            "error": "unknown_diagnostic_tool",
            "name": name,
            "known_tools": [tool["name"] for tool in self._inventory],
            "diagnostic_only": True,
        }, indent=2)

    async def run(
        self,
        *,
        tool: str,
        args: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        stdin: str | None = None,
        timeout_s: float = 300.0,
        output_encoding: str | None = None,
        observe_target: bool = False,
        startup_delay_s: float = 1.0,
        post_target_grace_s: float = 3.0,
    ) -> str:
        executable = self._resolve_tool(tool)
        if executable is None:
            return json.dumps({
                "error": "diagnostic_tool_unavailable",
                "tool": tool,
                "known_tools": self._inventory,
                "diagnostic_only": True,
            }, indent=2, ensure_ascii=False)
        error = self._validate_run(
            args=args,
            cwd=cwd,
            env=env,
            stdin=stdin,
            timeout_s=timeout_s,
            output_encoding=output_encoding,
            startup_delay_s=startup_delay_s,
            post_target_grace_s=post_target_grace_s,
        )
        if error:
            return json.dumps({
                "error": "invalid_diagnostic_command",
                "detail": error,
                "diagnostic_only": True,
            }, indent=2)

        resolved_cwd = self._resolve_cwd(cwd)
        if isinstance(resolved_cwd, str):
            return json.dumps({
                "error": "invalid_diagnostic_cwd",
                "detail": resolved_cwd,
                "diagnostic_only": True,
            }, indent=2)

        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        config = RunConfig(
            command=[executable, *args],
            cwd=str(resolved_cwd),
            env=merged_env,
            stdin=stdin,
            timeout_s=timeout_s,
            output_encoding=output_encoding,
        )
        before = self._snapshot_diagnostic_dir()
        subject: RunResult | None = None
        observer_stopped_after_target = False
        if observe_target:
            result, subject, observer_stopped_after_target = await self._run_with_target(
                config,
                startup_delay_s=startup_delay_s,
                post_target_grace_s=post_target_grace_s,
            )
        else:
            result = await self._runner.run(config)
        generated = self._changed_diagnostic_files(before)
        payload = self._format_result(
            tool=tool,
            executable=executable,
            args=args,
            cwd=resolved_cwd,
            result=result,
            subject=subject,
            generated=generated,
            observer_stopped_after_target=observer_stopped_after_target,
            sensitive_values=credential_like_env_values(env or {}),
        )
        return json.dumps(payload, indent=2, ensure_ascii=False)

    async def run_experiment(
        self, probe: object, steps: object, *, cwd: str = ".", timeout_s: float = 300.0,
    ) -> str:
        """Validate all commands and their shared defaults before running the probe."""
        if not isinstance(steps, list):
            raise ValueError("steps must be an array")
        precheck = DiagnosticStep.parse(self._project_dir, probe, "probe", cwd=cwd, timeout_s=timeout_s)
        if not precheck.assertions.active and not precheck.fresh_output_paths:
            raise ValueError("probe requires a runtime output assertion or a fresh output path")
        planned = [
            precheck,
            *(DiagnosticStep.parse(self._project_dir, value, f"steps[{index}]", cwd=cwd, timeout_s=timeout_s)
              for index, value in enumerate(steps)),
        ]
        results: list[DiagnosticStepResult] = []
        failed = False
        for step in planned:
            if failed:
                label = redact_sensitive_text(
                    step.command.label, credential_like_env_values(dict(step.command.env)),
                )
                result = DiagnosticStepResult(step.check_id, label, "skipped")
            else:
                result = await self._run_experiment_step(step)
                failed = result.status == "failed"
            results.append(result)
        return json.dumps(redact_sensitive_value({
            "diagnostic_only": True,
            "acceptance_evidence": False,
            "probe": asdict(results[0]),
            "steps": [asdict(result) for result in results[1:]],
        }), ensure_ascii=False)

    async def _run_experiment_step(self, step: DiagnosticStep) -> DiagnosticStepResult:
        command = step.command
        sensitive = credential_like_env_values(dict(command.env))
        try:
            before = await asyncio.to_thread(
                snapshot_output_paths, self._project_dir, step.fresh_output_paths,
            )
        except OSError as error:
            return DiagnosticStepResult(
                step.check_id, redact_sensitive_text(command.label, sensitive), "failed",
                (redact_sensitive_text(f"snapshot before command failed: {error}", sensitive),),
            )
        config = command_run_config(self._project_dir, command)
        before_artifacts = self._snapshot_diagnostic_dir()
        result = await self._runner.run(config)
        failures: list[str] = []
        if result.timed_out:
            failures.append("command timed out")
        elif result.exit_code != 0:
            failures.append(f"command exited with code {result.exit_code}")
        else:
            failures.extend(result_assertion_failures(step.assertions, result))
            if step.fresh_output_paths:
                try:
                    after = await asyncio.to_thread(
                        snapshot_output_paths, self._project_dir, step.fresh_output_paths,
                    )
                    if not changed_output_entries(before, after):
                        failures.append("no declared output file was created or changed")
                except OSError as error:
                    failures.append(f"snapshot after command failed: {error}")

        payload = self._format_result(
            tool=command.label,
            executable=command.argv[0],
            args=list(command.argv[1:]),
            cwd=Path(config.cwd),
            result=result,
            subject=None,
            generated=self._changed_diagnostic_files(before_artifacts),
            observer_stopped_after_target=False,
            sensitive_values=sensitive,
        )
        return DiagnosticStepResult(
            check_id=step.check_id,
            label=redact_sensitive_text(command.label, sensitive),
            status="failed" if failures else "passed",
            failures=tuple(redact_sensitive_text(item, sensitive)[:500] for item in failures),
            exit_code=result.exit_code,
            timed_out=result.timed_out,
            wall_time_s=payload["wall_time_s"],
            execution_log=payload.get("full_output", {}).get("execution"),
            stderr_tail=redact_sensitive_text(result.stderr, sensitive)[-800:],
            stdout_tail=redact_sensitive_text(result.stdout, sensitive)[-1_200:],
            generated_artifacts=tuple(payload["generated_artifacts"]),
        )

    def _resolve_tool(self, tool: str) -> str | None:
        candidate = Path(tool).expanduser()
        if candidate.is_absolute():
            return str(candidate.resolve()) if candidate.is_file() else None
        for item in self._inventory:
            if item["name"].casefold() == tool.casefold():
                return item["path"]
        discovered = shutil.which(tool)
        return str(Path(discovered).resolve()) if discovered else None

    def _resolve_cwd(self, cwd: str | None) -> Path | str:
        candidate = Path(cwd).expanduser() if cwd else self._project_dir
        if not candidate.is_absolute():
            candidate = self._project_dir / candidate
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as error:
            return f"Cannot resolve cwd {candidate}: {error}"
        if not resolved.is_dir():
            return f"Diagnostic cwd is not a directory: {resolved}"
        return resolved

    @staticmethod
    def _validate_run(
        *,
        args: list[str],
        cwd: str | None,
        env: dict[str, str] | None,
        stdin: str | None,
        timeout_s: float,
        output_encoding: str | None,
        startup_delay_s: float,
        post_target_grace_s: float,
    ) -> str | None:
        if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
            return "args must be an array of strings"
        if len(args) > _MAX_ARGV_ITEMS:
            return f"args exceeds {_MAX_ARGV_ITEMS} items"
        if sum(len(arg) for arg in args) > _MAX_ARG_CHARS:
            return f"combined argument text exceeds {_MAX_ARG_CHARS} characters"
        if any("\x00" in arg for arg in args):
            return "arguments cannot contain NUL characters"
        if cwd is not None and not isinstance(cwd, str):
            return "cwd must be a string"
        if env is not None:
            if not isinstance(env, dict) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in env.items()
            ):
                return "env must map string names to string values"
            if any("\x00" in key or "=" in key or "\x00" in value for key, value in env.items()):
                return "env names cannot contain '=' or NUL, and values cannot contain NUL"
        if stdin is not None and not isinstance(stdin, str):
            return "stdin must be a string"
        if stdin is not None and len(stdin) > _MAX_STDIN_CHARS:
            return f"stdin exceeds {_MAX_STDIN_CHARS} characters"
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            return "timeout_s must be numeric"
        if not 1.0 <= float(timeout_s) <= _MAX_TIMEOUT_S:
            return f"timeout_s must be between 1 and {_MAX_TIMEOUT_S:g}"
        for name, value, maximum in (
            ("startup_delay_s", startup_delay_s, 30.0),
            ("post_target_grace_s", post_target_grace_s, 60.0),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"{name} must be numeric"
            if not 0.0 <= float(value) <= maximum:
                return f"{name} must be between 0 and {maximum:g}"
        if output_encoding is not None:
            if not isinstance(output_encoding, str):
                return "output_encoding must be a string"
            try:
                codecs.lookup(output_encoding)
            except LookupError:
                return f"unknown output encoding: {output_encoding}"
        return None

    async def _run_with_target(
        self,
        config: RunConfig,
        *,
        startup_delay_s: float,
        post_target_grace_s: float,
    ) -> tuple[RunResult, RunResult | None, bool]:
        observer = asyncio.create_task(self._runner.run(config))
        try:
            if startup_delay_s:
                await asyncio.sleep(startup_delay_s)
            if observer.done():
                return await observer, None, False

            subject = await self._runtime.run(repeat=1)
            stopped = False
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(observer), timeout=post_target_grace_s
                )
            except asyncio.TimeoutError:
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)
                result = RunResult(
                    stdout="",
                    stderr=(
                        "Diagnostic observer remained active after the subject ended "
                        "and was stopped by the harness."
                    ),
                    exit_code=-1,
                    wall_time_s=0.0,
                    timed_out=False,
                )
                stopped = True
            return result, subject, stopped
        except BaseException:
            if not observer.done():
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)
            raise

    def _snapshot_diagnostic_dir(self) -> dict[Path, tuple[int, int]]:
        snapshot: dict[Path, tuple[int, int]] = {}
        for path in self.diagnostic_dir.rglob("*"):
            if path.is_file():
                try:
                    stat = path.stat()
                except OSError:
                    continue
                snapshot[path] = (stat.st_size, stat.st_mtime_ns)
        return snapshot

    def _changed_diagnostic_files(
        self, before: dict[Path, tuple[int, int]]
    ) -> list[Path]:
        changed: list[Path] = []
        for path in self.diagnostic_dir.rglob("*"):
            if not path.is_file():
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if before.get(path) != (stat.st_size, stat.st_mtime_ns):
                if self._artifacts is not None:
                    try:
                        self._artifacts.record_session_file(path)
                    except ValueError:
                        continue
                changed.append(path)
        return sorted(changed)

    def _format_result(
        self,
        *,
        tool: str,
        executable: str,
        args: list[str],
        cwd: Path,
        result: RunResult,
        subject: RunResult | None,
        generated: list[Path],
        observer_stopped_after_target: bool,
        sensitive_values: tuple[str, ...],
    ) -> dict[str, Any]:
        self._sequence += 1
        stdout = redact_sensitive_text(result.stdout, sensitive_values)
        stderr = redact_sensitive_text(result.stderr, sensitive_values)
        command_log = redact_sensitive_text(
            "diagnostic_only=true\n"
            f"argv={json.dumps([executable, *args], ensure_ascii=False)}\n"
            f"cwd={cwd}\n"
            f"exit_code={result.exit_code} timed_out={result.timed_out} "
            f"wall_time_s={result.wall_time_s:.6f}\n"
            f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            sensitive_values,
        )
        full_output: dict[str, str] = {}
        if self._artifacts is not None:
            for stream, content in (
                ("stdout", stdout),
                ("stderr", stderr),
                ("execution", command_log),
            ):
                if not content and stream != "execution":
                    continue
                path = self._artifacts.write_diagnostic_log(
                    self._sequence, stream, content
                )
                full_output[stream] = str(
                    path.relative_to(self._project_dir)
                ).replace("\\", "/")
            if subject is not None:
                subject_log = subject.execution_log or (
                    f"exit_code={subject.exit_code} timed_out={subject.timed_out} "
                    f"wall_time_s={subject.wall_time_s:.6f}\n"
                    f"--- stdout ---\n{subject.stdout}\n"
                    f"--- stderr ---\n{subject.stderr}"
                )
                path = self._artifacts.write_diagnostic_log(
                    self._sequence, "subject", subject_log
                )
                full_output["subject"] = str(
                    path.relative_to(self._project_dir)
                ).replace("\\", "/")

        stdout_preview, stderr_preview = _previews(stdout, stderr)
        payload: dict[str, Any] = {
            "diagnostic_only": True,
            "acceptance_evidence": False,
            "verification_changed": False,
            "tool": tool,
            "executable": executable,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "wall_time_s": round(result.wall_time_s, 6),
            "observer_stopped_after_target": observer_stopped_after_target,
            "stdout": stdout_preview,
            "stderr": stderr_preview,
            "generated_artifacts": [
                str(path.relative_to(self._project_dir)).replace("\\", "/")
                for path in generated
            ],
        }
        if full_output:
            payload["full_output"] = full_output
        if subject is not None:
            payload["subject"] = {
                "exit_code": subject.exit_code,
                "timed_out": subject.timed_out,
                "failure_phase": subject.failure_phase,
                "wall_time_s": round(subject.wall_time_s, 6),
                "diagnostic_only": True,
            }
        return payload
