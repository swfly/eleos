"""Durable, provenance-aware artifacts for one optimization session."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_ARTIFACT_NAMES = {
    "benchmark-observations.jsonl",
    "branch-provenance.jsonl",
    "cache-stats.json",
    "checkpoint.json",
    "code-map.json",
    "preflight-execution.log",
    "preflight.json",
    "report.md",
    "transcript.jsonl",
    "conversation.md",
    "llm-timeout-state.json",
}
_SENSITIVE_ENV_MARKERS = (
    "API_KEY",
    "AUTH",
    "CREDENTIAL",
    "PASSWORD",
    "SECRET",
    "TOKEN",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def credential_like_env_values(env: dict[str, str]) -> tuple[str, ...]:
    """Return non-trivial values whose environment names look credential-like."""
    return tuple(
        value
        for name, value in env.items()
        if (
            value
            and len(value) >= 4
            and any(marker in name.upper() for marker in _SENSITIVE_ENV_MARKERS)
        )
    )


def _looks_like_credential_name(name: str) -> bool:
    upper = name.upper()
    return (
        "API_KEY" in upper
        or upper.endswith((
            "AUTH",
            "AUTHORIZATION",
            "CREDENTIAL",
            "PASSWORD",
            "SECRET",
            "TOKEN",
        ))
    )


def redact_sensitive_text(
    text: str, additional_values: tuple[str, ...] = ()
) -> str:
    """Remove known secret environment values before durable persistence."""
    redacted = text
    values = (*credential_like_env_values(dict(os.environ)), *additional_values)
    for value in dict.fromkeys(value for value in values if len(value) >= 4):
        if value:
            redacted = redacted.replace(value, "[REDACTED]")
    return redacted


def redact_sensitive_value(value: Any) -> Any:
    """Recursively redact environment secrets in structured transcript data."""
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if _looks_like_credential_name(name):
                redacted[name] = "[REDACTED]"
            else:
                redacted[name] = redact_sensitive_value(item)
        return redacted
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_value(item) for item in value]
    return value


class SessionArtifacts:
    """Write authoritative session files while maintaining legacy latest copies."""

    def __init__(self, project_dir: Path, metadata: dict[str, Any]) -> None:
        self.root = project_dir.resolve() / ".eleos"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.session_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
        self.session_dir = self.root / "sessions" / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.started_at = _utc_now()
        self.is_resumed = False
        self._artifact_names: set[str] = set()
        self._manifest: dict[str, Any] = {
            "schema": 2,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "finished_at": None,
            "status": "created",
            "title": self._normalize_title(
                metadata.get("title") or metadata.get("objective")
                or metadata.get("target") or "Eleos session"
            ),
            "resume_count": 0,
            "resume_history": [],
            "metadata": metadata,
            "artifacts": [],
        }
        self._write_manifest()

    @classmethod
    def open_for_resume(
        cls, project_dir: Path, session_ref: str
    ) -> "SessionArtifacts":
        """Reopen one archived session by stable ID or the ``latest`` alias."""
        root = project_dir.resolve() / ".eleos"
        if session_ref == "latest":
            resumable = [
                item for item in cls.list_sessions(project_dir)
                if item.get("resumable")
            ]
            if not resumable:
                raise ValueError("No resumable Eleos session is available")
            session_ref = str(resumable[0]["session_id"])
        if not session_ref or Path(session_ref).name != session_ref:
            raise ValueError("Session reference must be a session ID or 'latest'")
        session_dir = (root / "sessions" / session_ref).resolve(strict=False)
        sessions_root = (root / "sessions").resolve(strict=False)
        try:
            session_dir.relative_to(sessions_root)
        except ValueError as error:
            raise ValueError("Session archive escapes the project session store") from error
        manifest = cls._read_json(session_dir / "session.json")
        if manifest.get("session_id") != session_ref:
            raise ValueError(f"Session archive {session_ref!r} does not exist or is invalid")
        checkpoint = cls._read_json(session_dir / "checkpoint.json")
        if checkpoint.get("session_id") != session_ref:
            raise ValueError(
                f"Session {session_ref!r} has no valid executable checkpoint"
            )
        if manifest.get("status") == "completed":
            raise ValueError(f"Session {session_ref!r} is already completed")
        active_pid = manifest.get("active_pid")
        if (
            manifest.get("status") == "running"
            and isinstance(active_pid, int)
            and cls._pid_is_alive(active_pid)
        ):
            raise ValueError(
                f"Session {session_ref!r} is still active in process {active_pid}"
            )

        instance = cls.__new__(cls)
        instance.root = root
        instance.session_id = session_ref
        instance.session_dir = session_dir
        instance.started_at = str(manifest.get("started_at") or _utc_now())
        instance.is_resumed = True
        instance._manifest = manifest
        instance._artifact_names = set(
            name for name in manifest.get("artifacts", []) if isinstance(name, str)
        )
        resumed_at = _utc_now()
        history = list(instance._manifest.get("resume_history") or [])
        history.append({
            "resumed_at": resumed_at,
            "previous_status": instance._manifest.get("status", "unknown"),
            "previous_finished_at": instance._manifest.get("finished_at"),
            "previous_error": instance._manifest.get("error"),
        })
        instance._manifest["schema"] = 2
        instance._manifest["status"] = "resuming"
        instance._manifest["finished_at"] = None
        instance._manifest["resumed_at"] = resumed_at
        instance._manifest["resume_count"] = int(
            instance._manifest.get("resume_count") or 0
        ) + 1
        instance._manifest["resume_history"] = history
        instance._manifest.pop("error", None)
        instance._write_manifest(force_latest=True)
        instance._sync_legacy_latest()
        return instance

    @classmethod
    def list_sessions(cls, project_dir: Path) -> list[dict[str, Any]]:
        """Return archived manifests, newest activity first."""
        sessions = project_dir.resolve() / ".eleos" / "sessions"
        if not sessions.is_dir():
            return []
        manifests: list[dict[str, Any]] = []
        for path in sessions.iterdir():
            if not path.is_dir():
                continue
            manifest = cls._read_json(path / "session.json")
            if manifest.get("session_id") != path.name:
                continue
            manifest = dict(manifest)
            manifest["title"] = cls._normalize_title(
                manifest.get("title")
                or (manifest.get("metadata") or {}).get("objective")
                or (manifest.get("metadata") or {}).get("target")
                or path.name
            )
            active_pid = manifest.get("active_pid")
            manifest["active"] = bool(
                manifest.get("status") == "running"
                and isinstance(active_pid, int)
                and cls._pid_is_alive(active_pid)
            )
            manifest["resumable"] = (
                manifest.get("status") != "completed"
                and not manifest["active"]
                and cls._read_json(path / "checkpoint.json").get("session_id")
                == path.name
            )
            manifests.append(manifest)
        return sorted(
            manifests,
            key=lambda item: str(
                item.get("resumed_at") or item.get("started_at") or ""
            ),
            reverse=True,
        )

    def reset_stream(self, name: str) -> Path:
        """Create an empty session stream and reset its legacy latest copy."""
        self._validate_name(name)
        self._record_artifact(name)
        for path in self._paths(name):
            self._atomic_write(path, "")
        return self.session_dir / name

    def ensure_stream(self, name: str) -> Path:
        """Keep an existing stream on resume, creating it only when absent."""
        self._validate_name(name)
        path = self.session_dir / name
        if path.exists():
            self._record_artifact(name)
            return path
        return self.reset_stream(name)

    def read_checkpoint(self) -> dict[str, Any]:
        checkpoint = self._read_json(self.session_dir / "checkpoint.json")
        if checkpoint.get("session_id") != self.session_id:
            raise ValueError("Session checkpoint is missing or belongs to another session")
        return checkpoint

    def read_json(self, name: str) -> dict[str, Any]:
        """Read one supported JSON artifact from this session archive."""
        self._validate_name(name)
        return self._read_json(self.session_dir / name)

    def append_jsonl(self, name: str, payload: dict[str, Any]) -> None:
        """Append one JSON line to the authoritative and latest streams."""
        self._validate_name(name)
        self._record_artifact(name)
        record = redact_sensitive_value({**payload, "session_id": self.session_id})
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for path in self._paths(name):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())

    def write_text(self, name: str, content: str) -> Path:
        """Atomically write a session artifact and its legacy latest copy."""
        self._validate_name(name)
        self._record_artifact(name)
        for path in self._paths(name):
            self._atomic_write(path, content)
        return self.session_dir / name

    def write_json(self, name: str, payload: dict[str, Any]) -> Path:
        return self.write_text(
            name, json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
        )

    def last_command_log_sequence(self, directory: str, prefix: str) -> int:
        """Continue command log numbering when reopening a session archive."""
        return max((
            int(path.name.split(".", 1)[0].removeprefix(prefix + "-"))
            for path in (self.session_dir / directory).glob(f"{prefix}-*.log")
            if path.name.split(".", 1)[0].removeprefix(prefix + "-").isdigit()
        ), default=0)

    def write_run_log(self, sequence: int, stream: str, content: str) -> Path:
        """Persist one complete command stream for targeted diagnostic reads."""
        if sequence < 1:
            raise ValueError("run log sequence must be positive")
        if stream not in {"stdout", "stderr", "execution"}:
            raise ValueError("run log stream must be stdout, stderr, or execution")
        name = f"runs/run-{sequence:04d}.{stream}.log"
        self._record_artifact(name)
        path = self.session_dir / name
        self._atomic_write(path, redact_sensitive_text(content))
        return path

    def write_diagnostic_log(self, sequence: int, stream: str, content: str) -> Path:
        """Persist complete evidence from one non-acceptance diagnostic command."""
        if sequence < 1:
            raise ValueError("diagnostic log sequence must be positive")
        if stream not in {"stdout", "stderr", "execution", "subject"}:
            raise ValueError(
                "diagnostic log stream must be stdout, stderr, execution, or subject"
            )
        name = f"diagnostics/diagnostic-{sequence:04d}.{stream}.log"
        self._record_artifact(name)
        path = self.session_dir / name
        self._atomic_write(path, redact_sensitive_text(content))
        return path

    def write_shell_log(self, sequence: int, stream: str, content: str) -> Path:
        """Persist complete output from one Agent host-shell command."""
        if sequence < 1:
            raise ValueError("shell log sequence must be positive")
        if stream not in {"stdout", "stderr", "execution"}:
            raise ValueError("shell log stream must be stdout, stderr, or execution")
        name = f"shell/shell-{sequence:04d}.{stream}.log"
        self._record_artifact(name)
        path = self.session_dir / name
        self._atomic_write(path, redact_sensitive_text(content))
        return path

    def record_session_file(self, path: Path) -> str:
        """Register a tool-produced file that already resides in this session."""
        resolved = path.resolve(strict=True)
        try:
            name = str(resolved.relative_to(self.session_dir)).replace("\\", "/")
        except ValueError as error:
            raise ValueError("Session artifact escapes the session directory") from error
        if not resolved.is_file():
            raise ValueError("Session artifact must be a regular file")
        self._record_artifact(name)
        return name

    def mark_running(self, *, model_settings: dict[str, Any] | None = None) -> None:
        if self._manifest["status"] not in {"created", "resuming"}:
            raise RuntimeError(
                f"Session {self.session_id} cannot start from "
                f"{self._manifest['status']}"
            )
        self._manifest["status"] = "running"
        self._manifest["active_pid"] = os.getpid()
        if model_settings is not None:
            self._manifest.setdefault("metadata", {}).update(model_settings)
            if self.is_resumed:
                self._manifest["resume_history"][-1].update(model_settings)
        self._write_manifest()

    def finish(
        self,
        status: str,
        *,
        summary: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if status not in {"completed", "blocked", "error", "cancelled", "paused"}:
            raise ValueError(f"Invalid session status: {status}")
        if self._manifest["status"] != "running":
            raise RuntimeError(
                f"Session {self.session_id} cannot finish from "
                f"{self._manifest['status']}"
            )
        self._manifest["status"] = status
        self._manifest.pop("active_pid", None)
        self._manifest["finished_at"] = _utc_now()
        if summary is not None:
            self._manifest["summary"] = summary
        if error:
            self._manifest["error"] = error
        self._write_manifest()

    def _record_artifact(self, name: str) -> None:
        if name in self._artifact_names:
            return
        self._artifact_names.add(name)
        self._manifest["artifacts"] = sorted(self._artifact_names)
        self._write_manifest()

    def _write_manifest(self, *, force_latest: bool = False) -> None:
        content = json.dumps(
            self._manifest, indent=2, ensure_ascii=False, sort_keys=True
        )
        self._atomic_write(self.session_dir / "session.json", content)
        latest = self.root / "session.json"
        current = self._read_json(latest)
        current_started = str(current.get("started_at") or "")
        if (
            force_latest
            or
            current.get("session_id") == self.session_id
            or current_started <= self.started_at
        ):
            self._atomic_write(latest, content)

    def _sync_legacy_latest(self) -> None:
        """Make legacy latest files match the archive selected for resume."""
        for name in self._artifact_names:
            if "/" in name or name not in _ARTIFACT_NAMES:
                continue
            archived = self.session_dir / name
            if not archived.is_file():
                continue
            try:
                content = archived.read_text(encoding="utf-8")
            except OSError:
                continue
            self._atomic_write(self.root / name, content)

    def _paths(self, name: str) -> tuple[Path, ...]:
        archived = self.session_dir / name
        latest = self._read_json(self.root / "session.json")
        if latest.get("session_id") == self.session_id:
            return archived, self.root / name
        return (archived,)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError, TypeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name == "nt":
            # On Windows os.kill(pid, 0) terminates the process with exit code 0.
            import ctypes
            from ctypes import wintypes

            synchronize = 0x00100000
            error_invalid_parameter = 87
            wait_object_0 = 0
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel32.CloseHandle.restype = wintypes.BOOL

            process = kernel32.OpenProcess(synchronize, False, pid)
            if not process:
                # Treat access denied and other inconclusive failures as active.
                return ctypes.get_last_error() != error_invalid_parameter
            try:
                return kernel32.WaitForSingleObject(process, 0) != wait_object_0
            finally:
                kernel32.CloseHandle(process)

        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True

    @staticmethod
    def _normalize_title(value: object, limit: int = 80) -> str:
        title = " ".join(str(value).split()) or "Eleos session"
        if len(title) <= limit:
            return title
        return title[: limit - 1].rstrip() + "..."

    @staticmethod
    def _validate_name(name: str) -> None:
        if name not in _ARTIFACT_NAMES:
            raise ValueError(f"Unsupported session artifact: {name}")

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}-", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
