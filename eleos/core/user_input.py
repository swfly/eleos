"""Session-scoped user input delivered to the next LLM request."""

from __future__ import annotations

import asyncio
from collections import deque
from threading import Lock


class UserInputMailbox:
    """Keep user context across operations and state-machine transitions."""

    def __init__(self) -> None:
        self._items: deque[str] = deque()
        self._lock = Lock()
        self._available = asyncio.Event()

    def put(self, text: str) -> None:
        text = text.strip()
        if not text:
            raise ValueError("user input cannot be empty")
        with self._lock:
            self._items.append(text)
            self._available.set()

    def drain(self) -> list[str]:
        with self._lock:
            items = list(self._items)
            self._items.clear()
            self._available.clear()
            return items

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._items)

    async def wait(self) -> None:
        while not self.has_pending():
            await self._available.wait()
