from __future__ import annotations

import asyncio
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from eleos.cache import InterProcessFileLock, PersistentCache


class InterProcessFileLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_wait_is_async_and_release_allows_next_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "build.lock"
            owner = InterProcessFileLock(path, poll_interval_s=0.005)
            waiter = InterProcessFileLock(path, poll_interval_s=0.005)
            await owner.acquire()
            acquired = asyncio.Event()

            async def wait_for_lock() -> None:
                async with waiter:
                    acquired.set()

            task = asyncio.create_task(wait_for_lock())
            ticks = 0
            for _ in range(10):
                await asyncio.sleep(0.005)
                ticks += 1
            self.assertFalse(acquired.is_set())
            self.assertEqual(ticks, 10)
            owner.release()
            await asyncio.wait_for(task, timeout=1)
            self.assertTrue(acquired.is_set())

    async def test_cancelled_waiter_does_not_leak_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "build.lock"
            owner = InterProcessFileLock(path, poll_interval_s=0.005)
            await owner.acquire()
            waiter = InterProcessFileLock(path, poll_interval_s=0.005)
            task = asyncio.create_task(waiter.acquire())
            await asyncio.sleep(0.02)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            owner.release()

            replacement = InterProcessFileLock(path, poll_interval_s=0.005)
            await asyncio.wait_for(replacement.acquire(), timeout=1)
            replacement.release()

    async def test_different_lock_paths_do_not_block(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = InterProcessFileLock(root / "first.lock")
            second = InterProcessFileLock(root / "second.lock")
            await first.acquire()
            await asyncio.wait_for(second.acquire(), timeout=0.2)
            second.release()
            first.release()

    async def test_lock_is_enforced_across_processes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock_path = root / "build.lock"
            marker = root / "acquired"
            owner = InterProcessFileLock(lock_path, poll_interval_s=0.005)
            await owner.acquire()
            script = (
                "import asyncio, sys\n"
                "from pathlib import Path\n"
                "from eleos.cache import InterProcessFileLock\n"
                "async def main():\n"
                "    async with InterProcessFileLock(Path(sys.argv[1]), 0.005):\n"
                "        Path(sys.argv[2]).write_text('acquired', encoding='utf-8')\n"
                "asyncio.run(main())\n"
            )
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                script,
                str(lock_path),
                str(marker),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(Path(__file__).resolve().parents[1]),
            )
            await asyncio.sleep(0.1)
            self.assertFalse(marker.exists())
            owner.release()
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=3)
            self.assertEqual(process.returncode, 0, (stdout + stderr).decode())
            self.assertEqual(marker.read_text(encoding="utf-8"), "acquired")

    async def test_synchronous_cache_maintenance_waits_for_async_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory) / "cache")
            cache.put("profile", {"revision": 1}, {"result": "cached"})
            owner = InterProcessFileLock(
                cache.coordination_lock_path, poll_interval_s=0.005
            )
            await owner.acquire()
            started = threading.Event()
            finished = threading.Event()

            def clear_cache():
                started.set()
                result = cache.clear()
                finished.set()
                return result

            task = asyncio.create_task(asyncio.to_thread(clear_cache))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            await asyncio.sleep(0.05)
            self.assertFalse(finished.is_set())

            owner.release()
            result = await asyncio.wait_for(task, timeout=1)
            self.assertTrue(finished.is_set())
            self.assertEqual(result.removed_entries, 1)
            self.assertEqual(cache.summary()["entries"], 0)


if __name__ == "__main__":
    unittest.main()
