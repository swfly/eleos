from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from eleos.cache import ArtifactBundleStore, InterProcessFileLock, PersistentCache
from eleos.__main__ import _MAX_CONTEXT_BYTES, _read_context_files, main


def _write_interrupted_restore(root: Path, *, journal: bool = True) -> Path:
    (root / "app").write_bytes(b"installed")
    workspace = root / ".eleos" / "artifact-restore" / "interrupted"
    backup = workspace / "backup" / "0"
    backup.parent.mkdir(parents=True)
    backup.write_bytes(b"original")
    if journal:
        (workspace / "transaction.json").write_text(json.dumps({
            "schema": 1,
            "entries": [{"path": "app", "backup": "0", "existed": True}],
        }), encoding="utf-8")
    return workspace


def _cli(*arguments: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-m", "eleos", *arguments],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        check=False,
        env={**os.environ, "PYTHONUTF8": "1"},
    )


class RestoreMaintenanceCLITests(unittest.TestCase):
    def test_help_exposes_build_mode_and_repeatable_constraints(self) -> None:
        result = _cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        output = result.stdout.decode()
        self.assertIn("--mode {runtime,build}", output)
        self.assertIn("--constraint CONSTRAINT", output)
        self.assertIn("--context-file PATH", output)
        self.assertIn("--reset-path RESET_PATH", output)
        self.assertIn("--trial-timeout-s TRIAL_TIMEOUT_S", output)
        self.assertIn("--reasoning-effort EFFORT", output)
        self.assertIn("--observer-reasoning-effort EFFORT", output)

    def test_headless_omitted_mode_and_target_are_left_for_init_to_infer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(sys, "argv", ["eleos", "--headless", directory]),
                patch("eleos.__main__._run_headless", new_callable=AsyncMock) as run,
            ):
                main()

            self.assertEqual(run.await_count, 1)
            self.assertIsNone(run.await_args.kwargs["optimization_mode"])
            self.assertIsNone(run.await_args.kwargs["target"])
            self.assertIsNone(run.await_args.kwargs["reasoning_effort"])
            self.assertIsNone(run.await_args.kwargs["observer_reasoning_effort"])

    def test_headless_reasoning_effort_is_forwarded_and_inherited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(sys, "argv", [
                    "eleos", "--headless", directory,
                    "--model", "openai/gpt-5.6-sol",
                    "--reasoning-effort", "max",
                ]),
                patch("eleos.__main__._run_headless", new_callable=AsyncMock) as run,
            ):
                main()

            self.assertEqual(run.await_args.kwargs["reasoning_effort"], "max")
            self.assertEqual(
                run.await_args.kwargs["observer_reasoning_effort"], "max"
            )

    def test_context_files_accept_utf8_bom_and_preserve_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workflow.md"
            path.write_bytes(b"\xef\xbb\xbf# Workflow\n\nRun the verified case.\n")

            documents = _read_context_files([str(path)])

            self.assertEqual(len(documents), 1)
            self.assertIn(f"Source: {path.resolve()}", documents[0])
            self.assertIn("# Workflow", documents[0])
            self.assertNotIn("\ufeff", documents[0])

    def test_context_files_reject_empty_invalid_and_oversized_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty = root / "empty.md"
            empty.write_text(" \n", encoding="utf-8")
            invalid = root / "invalid.md"
            invalid.write_bytes(b"\xff")
            oversized = root / "oversized.md"
            oversized.write_bytes(b"x" * (_MAX_CONTEXT_BYTES + 1))

            with self.assertRaisesRegex(ValueError, "empty"):
                _read_context_files([str(empty)])
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                _read_context_files([str(invalid)])
            with self.assertRaisesRegex(ValueError, "exceed"):
                _read_context_files([str(oversized)])

    def test_empty_status_and_recovery_do_not_start_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            status = _cli("--restore-status", directory)
            self.assertEqual(status.returncode, 0, status.stderr.decode())
            self.assertEqual(json.loads(status.stdout), {"transactions": []})

            recovery = _cli("--recover-restores", directory)
            self.assertEqual(recovery.returncode, 0, recovery.stderr.decode())
            self.assertEqual(
                json.loads(recovery.stdout),
                {"recovered": 0, "transactions": []},
            )

    def test_status_and_recovery_restore_original_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = _write_interrupted_restore(root)

            status = _cli("--restore-status", directory)
            self.assertEqual(status.returncode, 0, status.stderr.decode())
            transactions = json.loads(status.stdout)["transactions"]
            self.assertEqual(len(transactions), 1)
            self.assertEqual(transactions[0]["workspace"], workspace.name)
            self.assertEqual(transactions[0]["state"], "recoverable")
            self.assertEqual(transactions[0]["artifacts"], ["app"])
            self.assertEqual(transactions[0]["backup_slots"], ["0"])

            recovery = _cli("--recover-restores", directory)
            self.assertEqual(recovery.returncode, 0, recovery.stderr.decode())
            self.assertEqual(json.loads(recovery.stdout)["recovered"], 1)
            self.assertEqual((root / "app").read_bytes(), b"original")
            self.assertFalse(workspace.exists())

    def test_unjournaled_backup_fails_and_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = _write_interrupted_restore(root, journal=False)

            recovery = _cli("--recover-restores", directory)

            self.assertEqual(recovery.returncode, 2)
            payload = json.loads(recovery.stderr)
            self.assertIn("no recovery journal", payload["error"])
            self.assertEqual(payload["transactions"][0]["state"], "unresolved")
            self.assertEqual(
                (workspace / "backup" / "0").read_bytes(), b"original"
            )


class RestoreMaintenanceCoordinationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cli_recovery_waits_for_artifact_set_build_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_interrupted_restore(root)
            store = ArtifactBundleStore(
                root, PersistentCache(root / ".eleos" / "cache")
            )
            owner = InterProcessFileLock(
                store.build_lock_path(["app"]), poll_interval_s=0.005
            )
            await owner.acquire()
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "eleos",
                "--recover-restores",
                directory,
                cwd=str(Path(__file__).resolve().parents[1]),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.sleep(0.1)
            self.assertIsNone(process.returncode)
            self.assertEqual((root / "app").read_bytes(), b"installed")

            owner.release()
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=3)
            self.assertEqual(process.returncode, 0, (stdout + stderr).decode())
            self.assertEqual(json.loads(stdout)["recovered"], 1)
            self.assertEqual((root / "app").read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
