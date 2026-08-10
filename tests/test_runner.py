from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

from eleos.shell.runner import RunConfig, RunResult, Runner


class _SequenceRunner(Runner):
    def __init__(self, results: list[RunResult]) -> None:
        self.results = iter(results)

    async def run(self, config, on_stdout=None, on_stderr=None) -> RunResult:
        return next(self.results)


class RepeatedRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_failure_returns_command_and_cwd_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing-command.exe")
            result = await Runner().run(RunConfig(
                [missing, "--probe"], cwd=directory
            ))

            self.assertEqual(result.exit_code, 127)
            self.assertIn("Failed to start command", result.stderr)
            self.assertIn("missing-command.exe", result.stderr)
            self.assertIn(directory, result.stderr)

    async def test_runner_pipes_declared_stdin_and_closes_it(self) -> None:
        result = await Runner().run(RunConfig(
            [sys.executable, "-c", "import sys; print(sys.stdin.read())"],
            stdin="exact-script-input",
        ))

        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.stdout.strip(), "exact-script-input")

    async def test_runner_decodes_windows_chinese_output(self) -> None:
        script = (
            "import os, sys, time; "
            "data='构建失败：无法解析外部符号\\n'.encode('cp936'); "
            "os.write(sys.stdout.fileno(), data[:5]); "
            "time.sleep(0.02); os.write(sys.stdout.fileno(), data[5:])"
        )
        result = await Runner().run(RunConfig([sys.executable, "-c", script]))

        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.stdout, "构建失败：无法解析外部符号\n")

    async def test_runner_decodes_mixed_utf8_and_chinese_code_page_lines(self) -> None:
        script = (
            "import os, sys; "
            "os.write(sys.stdout.fileno(), 'UTF-8 日志\\n'.encode('utf-8')); "
            "os.write(sys.stdout.fileno(), '本地代码页日志\\n'.encode('cp936'))"
        )
        result = await Runner().run(RunConfig([sys.executable, "-c", script]))

        self.assertEqual(result.stdout, "UTF-8 日志\n本地代码页日志\n")

    async def test_runner_honors_explicit_output_encoding(self) -> None:
        script = (
            "import os, sys; "
            "os.write(sys.stderr.fileno(), '明确编码\\n'.encode('utf-16-le'))"
        )
        result = await Runner().run(RunConfig(
            [sys.executable, "-c", script], output_encoding="utf-16-le"
        ))

        self.assertEqual(result.stderr, "明确编码\n")

    async def test_later_failure_is_not_hidden_by_first_run(self) -> None:
        runner = _SequenceRunner([
            RunResult("ok", "", 0, 0.1),
            RunResult("", "boom", 7, 0.2),
        ])
        result = await runner.run_repeated(RunConfig(["unused"]), repeat=3)
        self.assertEqual(result.exit_code, 7)
        self.assertEqual(result.stderr, "boom")
        self.assertEqual(result.completed_runs, 2)

    async def test_output_drift_marks_benchmark_inconsistent(self) -> None:
        runner = _SequenceRunner([
            RunResult("first", "", 0, 0.1),
            RunResult("second", "", 0, 0.2),
        ])
        result = await runner.run_repeated(RunConfig(["unused"]), repeat=2)
        self.assertFalse(result.outputs_consistent)
        self.assertEqual(result.completed_runs, 2)

    async def test_successful_runs_report_median_and_stdev(self) -> None:
        runner = _SequenceRunner([
            RunResult("same", "", 0, 0.3),
            RunResult("same", "", 0, 0.1),
            RunResult("same", "", 0, 0.2),
        ])
        result = await runner.run_repeated(RunConfig(["unused"]), repeat=3)
        self.assertAlmostEqual(result.wall_time_s, 0.2)
        self.assertAlmostEqual(result.time_stdev or 0, 0.1)
        self.assertTrue(result.outputs_consistent)
        self.assertEqual(result.completed_runs, 3)

    async def test_cancellation_terminates_child_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "survived"
            script = (
                "import pathlib, sys, time; "
                "time.sleep(0.2); pathlib.Path(sys.argv[1]).write_text('bad')"
            )
            task = asyncio.create_task(Runner().run(RunConfig([
                sys.executable, "-c", script, str(marker)
            ])))
            await asyncio.sleep(0.03)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.25)
            self.assertFalse(marker.exists())

    async def test_cancellation_terminates_descendant_process_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ready = root / "ready"
            survived = root / "descendant-survived"
            child_script = (
                "import pathlib,sys,time; time.sleep(2.0); "
                "pathlib.Path(sys.argv[1]).write_text('bad')"
            )
            parent_script = (
                "import pathlib,subprocess,sys,time; "
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
                "pathlib.Path(sys.argv[3]).write_text('ready'); time.sleep(10)"
            )
            task = asyncio.create_task(Runner().run(RunConfig([
                sys.executable,
                "-c",
                parent_script,
                child_script,
                str(survived),
                str(ready),
            ], timeout_s=20)))
            for _ in range(100):
                if ready.exists():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(ready.exists())

            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(2.2)
            self.assertFalse(survived.exists())


if __name__ == "__main__":
    unittest.main()
