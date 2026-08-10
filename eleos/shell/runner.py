"""Async subprocess runner with timing and streaming I/O capture."""

from __future__ import annotations

import asyncio
import codecs
import json
import locale
import os
import signal
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from collections.abc import Awaitable, Callable
from pathlib import Path

from eleos.core.session_artifacts import redact_sensitive_text


@dataclass
class RunConfig:
    """Configuration for a subprocess run."""

    command: list[str]
    cwd: str | None = None
    timeout_s: float = 300.0
    env: dict[str, str] | None = None
    stdin: str | None = None
    # Optional override for programs with a known redirected-output encoding.
    # Automatic decoding otherwise accepts UTF-8, the host code page, and GB18030.
    output_encoding: str | None = None


@dataclass
class RunResult:
    """Result of a subprocess execution."""

    stdout: str
    stderr: str
    exit_code: int
    wall_time_s: float
    timed_out: bool = False
    # Multi-run stats (populated when repeat > 1)
    all_times: list[float] = field(default_factory=list)
    time_min: float | None = None
    time_median: float | None = None
    time_stdev: float | None = None
    completed_runs: int = 1
    outputs_consistent: bool = True
    # The measured workload's process wall time when wall_time_s is supplied by
    # a declared numeric metric probe.
    external_wall_time_s: float | None = None
    all_external_wall_times: list[float] = field(default_factory=list)
    # Set by higher-level interpreters when a multi-phase operation fails.
    failure_phase: str | None = None
    # Complete phase-labelled command output assembled by higher-level
    # interpreters. This is diagnostic provenance, not correctness output.
    execution_log: str = ""


async def run_repeated_operation(
    operation: Callable[[], Awaitable[RunResult]],
    repeat: int = 1,
) -> RunResult:
    """Repeat any measured operation with one shared statistics policy."""
    repeat = max(1, repeat)
    first_result = await operation()
    if repeat == 1 or first_result.exit_code != 0 or first_result.timed_out:
        return first_result

    times = [first_result.wall_time_s]
    execution_logs = [first_result.execution_log]
    external_times = (
        [first_result.external_wall_time_s]
        if first_result.external_wall_time_s is not None
        else []
    )
    outputs_consistent = True
    for _ in range(repeat - 1):
        result = await operation()
        execution_logs.append(result.execution_log)
        times.append(result.wall_time_s)
        if result.external_wall_time_s is not None:
            external_times.append(result.external_wall_time_s)
        if result.exit_code != 0 or result.timed_out:
            return RunResult(
                stdout=first_result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                wall_time_s=statistics.median(times),
                external_wall_time_s=(
                    statistics.median(external_times) if external_times else None
                ),
                timed_out=result.timed_out,
                all_times=times,
                all_external_wall_times=external_times,
                time_min=min(times),
                time_median=statistics.median(times),
                time_stdev=(
                    statistics.stdev(times) if len(times) > 1 else 0.0
                ),
                completed_runs=len(times),
                outputs_consistent=outputs_consistent,
                failure_phase=result.failure_phase,
                execution_log=_combined_execution_logs(execution_logs),
            )
        outputs_consistent &= result.stdout == first_result.stdout

    median = statistics.median(times)
    return RunResult(
        stdout=first_result.stdout,
        stderr=first_result.stderr,
        exit_code=first_result.exit_code,
        wall_time_s=median,
        external_wall_time_s=(
            statistics.median(external_times) if external_times else None
        ),
        timed_out=False,
        all_times=times,
        all_external_wall_times=external_times,
        time_min=min(times),
        time_median=median,
        time_stdev=statistics.stdev(times) if len(times) > 1 else 0.0,
        completed_runs=len(times),
        outputs_consistent=outputs_consistent,
        execution_log=_combined_execution_logs(execution_logs),
    )


def _combined_execution_logs(logs: list[str]) -> str:
    populated = [(index, value) for index, value in enumerate(logs, start=1) if value]
    if len(populated) <= 1:
        return populated[0][1] if populated else ""
    return "".join(
        f"\n===== measurement sample {index} =====\n{value}"
        for index, value in populated
    )


class Runner:
    """Async subprocess runner with real-time output streaming."""

    async def run(
        self,
        config: RunConfig,
        on_stdout: asyncio.Queue[str] | None = None,
        on_stderr: asyncio.Queue[str] | None = None,
    ) -> RunResult:
        """Execute a command once and capture output with wall-clock timing."""
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []

        start = time.perf_counter()

        try:
            process_options: dict[str, object] = {}
            if os.name == "nt":
                process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            proc = await asyncio.create_subprocess_exec(
                *config.command,
                stdin=(
                    asyncio.subprocess.PIPE
                    if config.stdin is not None
                    else None
                ),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=config.cwd,
                env=config.env,
                start_new_session=(os.name == "posix"),
                **process_options,
            )
        except OSError as error:
            elapsed = time.perf_counter() - start
            diagnostic = redact_sensitive_text(
                "Failed to start command. "
                f"argv={json.dumps(config.command, ensure_ascii=False)}; "
                f"cwd={config.cwd}; "
                f"error={type(error).__name__}: {error}"
            )
            return RunResult(
                stdout="",
                stderr=diagnostic,
                exit_code=127,
                wall_time_s=elapsed,
                external_wall_time_s=elapsed,
            )

        assert proc.stdout is not None
        assert proc.stderr is not None

        async def _read_stream(
            stream: asyncio.StreamReader,
            parts: list[str],
            queue: asyncio.Queue[str] | None,
        ) -> None:
            if config.output_encoding is not None:
                decoder = codecs.getincrementaldecoder(config.output_encoding)(
                    errors="replace"
                )
                while True:
                    chunk = await stream.read(8192)
                    if not chunk:
                        break
                    decoded = decoder.decode(chunk, final=False)
                    if decoded:
                        parts.append(decoded)
                        if queue is not None:
                            await queue.put(decoded)
                decoded = decoder.decode(b"", final=True)
                if decoded:
                    parts.append(decoded)
                    if queue is not None:
                        await queue.put(decoded)
                return

            pending = bytearray()
            while True:
                chunk = await stream.read(8192)
                if not chunk:
                    break
                pending.extend(chunk)
                while True:
                    newline = pending.find(b"\n")
                    if newline < 0:
                        break
                    raw_line = bytes(pending[:newline + 1])
                    del pending[:newline + 1]
                    decoded = _decode_output(raw_line, config.output_encoding)
                    parts.append(decoded)
                    if queue is not None:
                        await queue.put(decoded)
            if pending:
                decoded = _decode_output(bytes(pending), config.output_encoding)
                parts.append(decoded)
                if queue is not None:
                    await queue.put(decoded)

        async def _write_stdin() -> None:
            if config.stdin is None or proc.stdin is None:
                return
            try:
                proc.stdin.write(config.stdin.encode())
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                proc.stdin.close()

        timed_out = False
        io_tasks = [
            asyncio.create_task(_read_stream(proc.stdout, stdout_parts, on_stdout)),
            asyncio.create_task(_read_stream(proc.stderr, stderr_parts, on_stderr)),
            asyncio.create_task(_write_stdin()),
            asyncio.create_task(proc.wait()),
        ]
        try:
            await asyncio.wait_for(
                asyncio.wait(io_tasks),
                timeout=config.timeout_s,
            )
            await asyncio.gather(*io_tasks)
        except asyncio.TimeoutError:
            timed_out = True
            await self._terminate_process(proc)
            # Termination closes the pipes, but their reader tasks may not have
            # consumed bytes already delivered by the child yet. Give them one
            # scheduler window to drain so timeout diagnostics are not lost.
            _done, pending = await asyncio.wait(io_tasks, timeout=0.25)
            for task in pending:
                task.cancel()
            await asyncio.gather(*io_tasks, return_exceptions=True)
        except asyncio.CancelledError:
            await self._terminate_process(proc)
            for task in io_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*io_tasks, return_exceptions=True)
            raise

        elapsed = time.perf_counter() - start

        return RunResult(
            stdout="".join(stdout_parts),
            stderr="".join(stderr_parts),
            exit_code=proc.returncode if proc.returncode is not None else -1,
            wall_time_s=elapsed,
            external_wall_time_s=elapsed,
            timed_out=timed_out,
        )

    @staticmethod
    async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            # The process was created as a new console process group. Notify the
            # whole group first: taskkill can take long enough to lose a timeout
            # race against a nearly-finished process, allowing post-timeout writes.
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
                await asyncio.wait_for(proc.wait(), timeout=0.25)
                return
            except (ProcessLookupError, asyncio.TimeoutError):
                pass
            except OSError:
                # GUI processes and detached console processes may not accept a
                # console control event; the process-tree fallback handles them.
                pass

            system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
            taskkill = system_root / "System32" / "taskkill.exe"
            killer: asyncio.subprocess.Process | None = None
            try:
                killer = await asyncio.create_subprocess_exec(
                    str(taskkill),
                    "/PID", str(proc.pid), "/T", "/F",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(killer.wait(), timeout=10.0)
                if killer.returncode != 0 and proc.returncode is None:
                    proc.kill()
            except (OSError, asyncio.TimeoutError):
                if killer is not None and killer.returncode is None:
                    killer.kill()
                    await killer.wait()
                if proc.returncode is None:
                    proc.kill()
        await proc.wait()

    async def run_repeated(
        self,
        config: RunConfig,
        repeat: int = 1,
    ) -> RunResult:
        """Run a command N times and return stats on wall time.

        Returns the first result's output augmented with timing stats from all
        runs. Subsequent runs contribute timing and output-consistency evidence.
        """
        return await run_repeated_operation(
            lambda: self.run(config),
            repeat=repeat,
        )


def _decode_output(data: bytes, explicit_encoding: str | None = None) -> str:
    """Decode one complete output line without corrupting local-code-page text."""
    if explicit_encoding is not None:
        return data.decode(explicit_encoding, errors="replace")

    encodings = ["utf-8", locale.getpreferredencoding(False), "gb18030"]
    tried: set[str] = set()
    for encoding in encodings:
        try:
            normalized = codecs.lookup(encoding).name
        except LookupError:
            continue
        if normalized in tried:
            continue
        tried.add(normalized)
        try:
            return data.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            continue

    fallback = locale.getpreferredencoding(False) or "utf-8"
    return data.decode(fallback, errors="replace")
