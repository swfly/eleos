"""Durable, searchable records of optimization hypotheses and outcomes."""

from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_STATUSES = {
    "proposed",
    "running",
    "accepted",
    "falsified",
    "diagnosed",
    "inconclusive",
    "blocked",
    "rejected_by_user",
}

_DIRECTION_TOKEN_RE = re.compile(r"[a-z0-9_./:-]+")
_DIRECTION_STOPWORDS = {
    "a", "an", "and", "by", "for", "from", "in", "into", "of", "on",
    "or", "the", "to", "with", "without", "this", "that", "use", "using",
    "preserve", "existing", "current", "exact", "same", "one", "only",
}

_BLOCKER_STOPWORDS = _DIRECTION_STOPWORDS | {
    "blocked", "blocker", "branch", "condition", "could", "failed",
    "failure", "missing", "requires", "required", "report", "result",
    "run", "runs", "running", "source", "current", "available",
    "unavailable", "cannot", "without", "evidence", "diagnostic",
}

_ATTEMPT_SUMMARY_CHARS = 180


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def direction_scope(direction: str, limit: int = 240) -> str:
    """Return the concise scope portion of a model-authored direction."""
    scope = re.split(
        r"\b(?:Evidence|Mechanism|Expected impact|Validation|Risk):",
        direction,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].rstrip(" -–—")
    scope = " ".join(scope.split())
    return scope[:limit].rstrip()


def direction_fingerprint(direction: str) -> str:
    """Return a stable exact-direction fingerprint for generic provenance."""
    normalized = " ".join(direction.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def direction_tokens(direction: str) -> frozenset[str]:
    """Extract non-trivial generic tokens for overlap reporting."""
    return frozenset(
        token for token in _DIRECTION_TOKEN_RE.findall(direction.casefold())
        if len(token) > 2 and token not in _DIRECTION_STOPWORDS
    )


def normalize_blocker_reason(reason: str, limit: int = 500) -> str:
    """Normalize volatile details while retaining the concrete blocker text."""
    normalized = str(reason or "").casefold()
    normalized = re.sub(r"0x[0-9a-f]+", "<hex>", normalized)
    normalized = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", normalized)
    normalized = " ".join(normalized.split())
    return normalized[:limit].rstrip()


def blocker_tokens(reason: str) -> frozenset[str]:
    """Extract stable terms used to detect a repeated external blocker."""
    return frozenset(
        token for token in _DIRECTION_TOKEN_RE.findall(
            normalize_blocker_reason(reason)
        )
        if len(token) > 2 and token not in _BLOCKER_STOPWORDS
    )


def blocker_fingerprint(reason: str) -> str:
    """Return a stable identity for a normalized external blocker."""
    tokens = sorted(blocker_tokens(reason))
    basis = " ".join(tokens) or normalize_blocker_reason(reason)
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:16]


def compact_attempt_summary(
    direction: str,
    description: str,
    *,
    limit: int = _ATTEMPT_SUMMARY_CHARS,
) -> str:
    """Build a bounded fallback summary from one direction and its outcome."""
    if limit < 80:
        raise ValueError("attempt summary limit is too small")
    scope_limit = min(72, max(32, limit // 2))
    scope = direction_scope(direction, scope_limit)
    evidence = " ".join(str(description).split())
    prefix = f"{scope} -> " if scope else ""
    remaining = limit - len(prefix)
    if len(evidence) > remaining:
        evidence = evidence[: max(0, remaining - 3)].rstrip() + "..."
    summary = (prefix + evidence).strip()
    return summary[:limit].rstrip()


@dataclass(frozen=True)
class HypothesisRecord:
    """One proposed optimization and the mechanical evidence collected for it."""

    hypothesis_id: str
    session_id: str
    sequence: int
    target: str
    optimization_mode: str
    objective: str
    direction: str
    status: str = "proposed"
    baseline_time_s: float | None = None
    best_time_s: float | None = None
    candidate_time_s: float | None = None
    speedup: float | None = None
    description: str = ""
    summary: str = ""
    scope: str = ""
    direction_fingerprint: str = ""
    blocked_reason: str = ""
    blocker_fingerprint: str = ""
    candidate_id: str | None = None
    created_at: str = ""
    updated_at: str = ""
    schema_version: int = 4

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class HypothesisLibrary:
    """Project-local experiment library stored as atomic JSON records."""

    def __init__(self, project_dir: Path) -> None:
        self._directory = project_dir.resolve() / ".eleos" / "hypotheses"

    def save(self, record: HypothesisRecord) -> Path:
        """Create or replace a hypothesis record atomically."""
        self._validate_id(record.hypothesis_id)
        if record.status not in _STATUSES:
            raise ValueError(f"Invalid hypothesis status: {record.status!r}")
        now = _utc_now()
        existing = self.get(record.hypothesis_id)
        normalized = replace(
            record,
            scope=record.scope or direction_scope(record.direction),
            direction_fingerprint=(
                record.direction_fingerprint
                or direction_fingerprint(record.direction)
            ),
            created_at=(existing.created_at if existing else record.created_at) or now,
            updated_at=now,
            schema_version=max(4, record.schema_version),
        )
        self._directory.mkdir(parents=True, exist_ok=True)
        destination = self._path(record.hypothesis_id)
        payload = json.dumps(
            normalized.as_dict(), indent=2, ensure_ascii=False, sort_keys=True
        )
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{record.hypothesis_id}-",
            suffix=".tmp",
            dir=self._directory,
            text=True,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, destination)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        return destination

    def get(self, hypothesis_id: str) -> HypothesisRecord | None:
        self._validate_id(hypothesis_id)
        try:
            payload = json.loads(self._path(hypothesis_id).read_text(encoding="utf-8"))
            # Read legacy records without preserving their execution-round semantics.
            if "sequence" not in payload:
                round_num = int(payload.pop("round_num", 0) or 0)
                branch_num = int(payload.pop("branch_num", 0) or 0)
                payload["sequence"] = round_num * 1000 + branch_num
            if payload.get("status") == "rejected":
                payload["status"] = "falsified"
            return HypothesisRecord(**payload)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

    def search(
        self,
        query: str = "",
        status: str | None = None,
        limit: int = 10,
    ) -> list[HypothesisRecord]:
        """Return recent records matching all query terms and an optional status."""
        if status is not None and status not in _STATUSES:
            raise ValueError(f"Invalid hypothesis status: {status!r}")
        terms = query.casefold().split()
        records: list[HypothesisRecord] = []
        if not self._directory.exists():
            return records
        for path in self._directory.glob("*.json"):
            record = self.get(path.stem)
            if record is None or (status is not None and record.status != status):
                continue
            searchable = " ".join(
                (record.direction, record.description, record.summary)
            ).casefold()
            if all(term in searchable for term in terms):
                records.append(record)
        records.sort(key=lambda item: item.updated_at, reverse=True)
        return records[:max(1, limit)]

    def measurements(self, record: HypothesisRecord) -> list[dict[str, Any]]:
        """Look up this direction's runs in its own session archive."""
        self._validate_id(record.session_id)
        sessions = self._directory.parent / "sessions"
        path = (sessions / record.session_id / "benchmark-observations.jsonl").resolve()
        if not path.is_relative_to(sessions.resolve()) or not path.is_file():
            return []
        observations = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # An interrupted append may leave a partial line.
                if not isinstance(row, dict) or row.get("session_id") != record.session_id:
                    continue
                if "hypothesis_id" in row:
                    matches = row["hypothesis_id"] == record.hypothesis_id
                else:
                    matches = row.get("context") == f"hypothesis {record.sequence}"
                if matches:
                    observations.append({k: v for k, v in row.items() if k != "environment"})
        return observations

    def session_ledger(
        self, session_id: str, limit: int | None = 80
    ) -> list[dict[str, Any]]:
        """Return compact structured records for strategize context."""
        records = self.session_records(session_id)
        selected = records if limit is None else records[-max(1, limit):]
        return [{
            "hypothesis_id": record.hypothesis_id,
            "sequence": record.sequence,
            "status": record.status,
            "scope": record.scope or direction_scope(record.direction),
            "fingerprint": record.direction_fingerprint or direction_fingerprint(record.direction),
            "blocked_reason": record.blocked_reason,
            "blocker_fingerprint": record.blocker_fingerprint,
            "candidate_time_s": record.candidate_time_s,
            "description": record.description[:300],
            "summary": record.summary or compact_attempt_summary(
                record.direction, record.description
            ),
        } for record in selected]

    def session_records(
        self,
        session_id: str,
        *,
        status: str | None = None,
    ) -> list[HypothesisRecord]:
        """Return complete records for one session in execution order."""
        if status is not None and status not in _STATUSES:
            raise ValueError(f"Invalid hypothesis status: {status!r}")
        records: list[HypothesisRecord] = []
        if not self._directory.exists():
            return records
        for path in self._directory.glob("*.json"):
            record = self.get(path.stem)
            if (
                record is not None
                and record.session_id == session_id
                and (status is None or record.status == status)
            ):
                records.append(record)
        records.sort(key=lambda item: item.sequence)
        return records

    def _path(self, hypothesis_id: str) -> Path:
        return self._directory / f"{hypothesis_id}.json"

    @staticmethod
    def _validate_id(hypothesis_id: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", hypothesis_id):
            raise ValueError(f"Unsafe hypothesis ID: {hypothesis_id!r}")
