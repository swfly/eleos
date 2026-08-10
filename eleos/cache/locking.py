"""Small cross-process file lock with asyncio-friendly acquisition."""

from __future__ import annotations

import asyncio
import errno
import os
import time
from pathlib import Path
from typing import BinaryIO

if os.name == "posix":
    import fcntl
elif os.name == "nt":
    import msvcrt


class InterProcessFileLock:
    """Advisory file lock that never blocks the asyncio event loop."""

    def __init__(self, path: Path, poll_interval_s: float = 0.05) -> None:
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        self.path = path.resolve()
        self.poll_interval_s = poll_interval_s
        self._handle: BinaryIO | None = None

    async def acquire(self) -> None:
        if self._handle is not None:
            raise RuntimeError(f"Lock is already held: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b", buffering=0)
        if os.name == "nt":
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
            handle.seek(0)
        try:
            while True:
                try:
                    self._try_acquire(handle)
                except OSError as error:
                    if error.errno not in {errno.EACCES, errno.EAGAIN}:
                        raise
                    await asyncio.sleep(self.poll_interval_s)
                    continue
                self._handle = handle
                return
        except BaseException:
            handle.close()
            raise

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            if os.name == "posix":
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            elif os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                raise RuntimeError(f"File locking is unsupported on os.name={os.name!r}")
        finally:
            handle.close()

    @staticmethod
    def _try_acquire(handle: BinaryIO) -> None:
        if os.name == "posix":
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            raise RuntimeError(f"File locking is unsupported on os.name={os.name!r}")

    async def __aenter__(self) -> InterProcessFileLock:
        await self.acquire()
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        self.release()


class SynchronousFileLock:
    """Blocking counterpart used by synchronous cache maintenance commands."""

    def __init__(self, path: Path, poll_interval_s: float = 0.05) -> None:
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        self.path = path.resolve()
        self.poll_interval_s = poll_interval_s
        self._handle: BinaryIO | None = None

    def acquire(self) -> None:
        if self._handle is not None:
            raise RuntimeError(f"Lock is already held: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b", buffering=0)
        if os.name == "nt":
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
            handle.seek(0)
        try:
            while True:
                try:
                    InterProcessFileLock._try_acquire(handle)
                except OSError as error:
                    if error.errno not in {errno.EACCES, errno.EAGAIN}:
                        raise
                    time.sleep(self.poll_interval_s)
                    continue
                self._handle = handle
                return
        except BaseException:
            handle.close()
            raise

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            if os.name == "posix":
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            elif os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                raise RuntimeError(f"File locking is unsupported on os.name={os.name!r}")
        finally:
            handle.close()

    def __enter__(self) -> SynchronousFileLock:
        self.acquire()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.release()
