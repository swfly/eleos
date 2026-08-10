"""Transport-neutral event stream for engines and frontends."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    LOG = "log"
    STATE = "state"
    CONTEXT = "context"
    DISCOVERY = "discovery"
    CACHE = "cache"


@dataclass(frozen=True)
class EngineEvent:
    kind: EventKind
    payload: Any


class EventBus:
    """Fan-out event bus; every subscriber receives every future event."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[EngineEvent]] = set()

    def subscribe(self, maxsize: int = 0) -> asyncio.Queue[EngineEvent]:
        queue: asyncio.Queue[EngineEvent] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[EngineEvent]) -> None:
        self._subscribers.discard(queue)

    async def publish(self, event: EngineEvent) -> None:
        for queue in tuple(self._subscribers):
            await queue.put(event)

    async def emit(self, kind: EventKind, payload: Any) -> None:
        await self.publish(EngineEvent(kind=kind, payload=payload))
