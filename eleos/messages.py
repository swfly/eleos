"""Shared message and event types for inter-module communication."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class AgentState(Enum):
    """Current state of the optimization agent."""

    IDLE = auto()
    THINKING = auto()      # Waiting for LLM response
    RUNNING = auto()       # Executing target program
    PROFILING = auto()     # Running detector-declared observations
    VERIFYING = auto()     # Checking correctness
    OPTIMIZING = auto()    # LLM editing code
    CONSOLIDATING = auto() # Integrating branch results
    BLOCKED = auto()       # Waiting for a concrete external condition
    DONE = auto()
    ERROR = auto()


@dataclass(frozen=True)
class HotSpot:
    """A single profiling hotspot."""

    function: str
    file: str
    line: int
    cumulative_time_s: float
    calls: int


@dataclass(frozen=True)
class RunResult:
    """Result of executing the target program."""

    stdout: str
    stderr: str
    exit_code: int
    wall_time_s: float


@dataclass(frozen=True)
class ProfileData:
    """Parsed profiling output."""

    hotspots: list[HotSpot]
    total_time_s: float
    source: str = "unknown"
    diagnostic: str | None = None


@dataclass(frozen=True)
class VerifyResult:
    """Result of output verification against baseline."""

    correct: bool
    diff: str | None = None


@dataclass
class AcceptedChangeRecord:
    """Record of one change accepted by mechanical verification."""

    sequence: int
    wall_time_s: float
    speedup: float
    correct: bool
    description: str = ""


@dataclass
class OptimizationState:
    """Full state of the optimization session, consumed by the dashboard."""

    state: AgentState = AgentState.IDLE
    accepted_changes: int = 0
    baseline_time_s: float = 0.0
    current_time_s: float = 0.0
    best_time_s: float = 0.0
    speedup: float = 1.0
    hotspots: list[HotSpot] = field(default_factory=list)
    history: list[AcceptedChangeRecord] = field(default_factory=list)
    target: str = ""
    objective: str = ""


# --- Engine event payloads (consumed by any presentation or API) ---


@dataclass(frozen=True)
class LogMessage:
    """A structured engine log entry."""

    text: str
    role: str = "system"  # "system", "agent", "observer", "user", "error"
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class StateUpdate:
    """Notification that optimization state has changed."""

    state: OptimizationState
