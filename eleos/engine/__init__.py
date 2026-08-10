"""Presentation-neutral engine package.

Concrete services live in `engine.session` and `engine.setup`. Keeping package
initialization light avoids importing the optimization policy from event users.
"""

from eleos.engine.events import EngineEvent, EventBus, EventKind

__all__ = ["EngineEvent", "EventBus", "EventKind"]
