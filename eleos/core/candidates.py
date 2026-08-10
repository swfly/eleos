"""Durable, mechanically replayable optimization candidates."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CandidateArtifact:
    """A verified branch result captured before its source rollback."""

    candidate_id: str
    sequence: int
    direction: str
    description: str
    time_s: float
    speedup: float
    edits: tuple[dict[str, str], ...]
    unified_diff: str
    reference_samples: tuple[float, ...] = ()
    candidate_samples: tuple[float, ...] = ()
    benchmark_observations: tuple[dict[str, Any], ...] = ()
    schema_version: int = 3

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class CandidateStore:
    """Persist candidates atomically under the project-owned Eleos directory."""

    def __init__(self, project_dir: Path) -> None:
        self._directory = project_dir.resolve() / ".eleos" / "candidates"

    def save(self, candidate: CandidateArtifact) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", candidate.candidate_id):
            raise ValueError(f"Unsafe candidate ID: {candidate.candidate_id!r}")
        self._directory.mkdir(parents=True, exist_ok=True)
        destination = self._directory / f"{candidate.candidate_id}.json"
        payload = json.dumps(
            candidate.as_dict(), indent=2, ensure_ascii=False, sort_keys=True
        )
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{candidate.candidate_id}-",
            suffix=".tmp",
            dir=self._directory,
            text=True,
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination
