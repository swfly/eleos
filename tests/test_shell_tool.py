from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from eleos.core.conversation import ToolCall
from eleos.core.session_artifacts import SessionArtifacts
from eleos.core.source_manager import SourceManager
from eleos.core.tools import ToolExecutor, get_tools_for_state
from eleos.verifier.checker import Checker


class _Runtime:
    pass


def _python_shell_command(script: str) -> str:
    executable = str(Path(sys.executable).resolve())
    if os.name == "nt":
        escaped_executable = executable.replace("'", "''")
        escaped_script = script.replace("'", "''")
        return f"& '{escaped_executable}' -c '{escaped_script}'"
    import shlex
    return shlex.join((executable, "-c", script))


class AgentShellToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_shell_is_available_in_transactional_execution_states(self) -> None:
        strategize = {
            tool["function"]["name"] for tool in get_tools_for_state("strategize")
        }
        branch = {
            tool["function"]["name"] for tool in get_tools_for_state("branch")
        }
        consolidate = {
            tool["function"]["name"] for tool in get_tools_for_state("consolidate")
        }

        self.assertNotIn("run_shell", strategize)
        self.assertIn("run_shell", branch)
        self.assertIn("run_shell", consolidate)

    async def test_shell_supports_cwd_env_stdin_unicode_and_full_logs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            work.mkdir()
            artifacts = SessionArtifacts(root, {})
            executor = ToolExecutor(
                SourceManager(root), _Runtime(), Checker(),
                session_artifacts=artifacts,
            )
            executor._run_target_called = True
            executor._last_run_valid = True
            script = (
                "import os,sys; "
                "print(sys.stdin.read().strip()); "
                "print(os.environ['ELEOS_SHELL_VALUE']); "
                "print(os.getcwd())"
            )

            result = await executor.execute(ToolCall(
                id="shell",
                name="run_shell",
                arguments={
                    "command": _python_shell_command(script),
                    "cwd": "work",
                    "env": {"ELEOS_SHELL_VALUE": "中文输出"},
                    "stdin": "stdin marker\n",
                    "timeout_s": 30,
                },
            ))
            payload = json.loads(result)

            self.assertEqual(payload["exit_code"], 0)
            self.assertFalse(payload["timed_out"])
            self.assertIn("stdin marker", payload["stdout"])
            self.assertIn("中文输出", payload["stdout"])
            self.assertEqual(Path(payload["cwd"]), work.resolve())
            self.assertFalse(payload["acceptance_evidence"])
            self.assertFalse(payload["verification_changed"])
            self.assertTrue(executor._run_target_called)
            self.assertTrue(executor._last_run_valid)
            for path in payload["full_output"].values():
                self.assertTrue((root / path).is_file())

    async def test_shell_timeout_and_credentials_are_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = SessionArtifacts(root, {})
            executor = ToolExecutor(
                SourceManager(root), _Runtime(), Checker(),
                session_artifacts=artifacts,
            )
            secret = "shell-secret-value"
            script = (
                "import os,time; "
                "print(os.environ['ELEOS_TEST_API_KEY'], flush=True); "
                "time.sleep(5)"
            )

            result = await executor.execute(ToolCall(
                id="shell-timeout",
                name="run_shell",
                arguments={
                    "command": _python_shell_command(script),
                    "env": {"ELEOS_TEST_API_KEY": secret},
                    "timeout_s": 1.0,
                },
            ))
            payload = json.loads(result)

            self.assertTrue(payload["timed_out"])
            self.assertNotIn(secret, result)
            self.assertIn("[REDACTED]", result)
            execution = root / payload["full_output"]["execution"]
            self.assertNotIn(secret, execution.read_text(encoding="utf-8"))

    async def test_shell_argument_errors_are_structured(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executor = ToolExecutor(
                SourceManager(Path(directory)), _Runtime(), Checker()
            )
            result = await executor.execute(ToolCall(
                id="bad-shell",
                name="run_shell",
                arguments={"command": "echo valid", "env": {"BAD": 1}},
            ))

            self.assertTrue(result.startswith("Error: [invalid_argument_type]"))


if __name__ == "__main__":
    unittest.main()
