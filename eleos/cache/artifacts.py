"""Materialized build-artifact bundles with transactional restoration."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shutil
import stat
import tempfile
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from eleos.cache.locking import SynchronousFileLock
from eleos.cache.store import (
    PersistentCache,
    artifact_fingerprint,
    artifact_fingerprint_v2,
    artifact_snapshot_fingerprint,
    canonical_json,
)


_BUNDLE_SCHEMA = 3
_GLOBAL_CAS_BUNDLE_SCHEMA = 2
_LEGACY_BUNDLE_SCHEMA = 1
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_TRANSACTION_SCHEMA = 2
_LEGACY_TRANSACTION_SCHEMA = 1
_MAX_TRANSACTION_BYTES = 1024 * 1024


class ArtifactBundleError(RuntimeError):
    """A bundle cannot be captured or restored safely."""


class ArtifactBundleCorrupt(ArtifactBundleError):
    """Stored bundle data does not match its manifest or cache identity."""


@dataclass(frozen=True)
class RestoreTransactionStatus:
    """Read-only operator view of one interrupted restore workspace."""

    workspace: str
    state: str
    artifacts: tuple[str, ...]
    backup_slots: tuple[str, ...]
    error: str | None = None


@dataclass(frozen=True)
class _RestoreTransaction:
    state: str
    entries: tuple[dict[str, object], ...]
    artifact_fingerprint: str | None = None
    fingerprint_schema: int | None = None


class ArtifactBundleStore:
    """Store build outputs beside their JSON cache entry and restore atomically."""

    def __init__(
        self, project_root: Path, cache: PersistentCache, namespace: str = "build"
    ) -> None:
        self.project_root = project_root.resolve()
        self.cache = cache
        self.namespace = namespace
        self.last_error: str | None = None
        self.last_restore_corrupt = False

    def capture(
        self,
        key: str,
        declared_paths: Iterable[str],
        expected_fingerprint: str,
    ) -> bool:
        """Capture a legacy-v1 fingerprint into the global CAS."""
        return self._capture(key, declared_paths, expected_fingerprint) is not None

    def capture_current(
        self,
        key: str,
        declared_paths: Iterable[str],
    ) -> str | None:
        """Capture outputs and return their stream-derived v2 fingerprint."""
        return self._capture(key, declared_paths, None)

    def _capture(
        self,
        key: str,
        declared_paths: Iterable[str],
        expected_fingerprint: str | None,
    ) -> str | None:
        """Capture current outputs. Failure only disables materialization."""
        self.last_error = None
        if not self.cache.enabled:
            return None
        temporary: Path | None = None
        try:
            declared = self._normalize_declared(declared_paths)
            if (
                expected_fingerprint is not None
                and artifact_fingerprint(self.project_root, declared)
                != expected_fingerprint
            ):
                raise ArtifactBundleError("Artifacts changed before bundle capture")

            bundle = self._bundle_path(key)
            bundle.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=bundle.parent))
            entries: list[dict[str, Any]] = []
            total_file_bytes = 0
            declared_pure = tuple(PurePosixPath(path) for path in declared)
            for logical in declared_pure:
                total_file_bytes += self._capture_node(
                    self.project_root / Path(*logical.parts),
                    logical,
                    declared_pure,
                    entries,
                )

            if expected_fingerprint is None:
                captured_fingerprint = artifact_snapshot_fingerprint(
                    declared, entries
                )
                final_fingerprint = artifact_fingerprint_v2(
                    self.project_root, declared
                )
                schema = _BUNDLE_SCHEMA
            else:
                captured_fingerprint = expected_fingerprint
                final_fingerprint = artifact_fingerprint(
                    self.project_root, declared
                )
                schema = _GLOBAL_CAS_BUNDLE_SCHEMA
            if final_fingerprint != captured_fingerprint:
                raise ArtifactBundleError("Artifacts changed during bundle capture")
            manifest = {
                "schema": schema,
                "key": key,
                "declared": declared,
                "artifact_fingerprint": captured_fingerprint,
                "total_file_bytes": total_file_bytes,
                "entries": sorted(entries, key=lambda item: item["path"]),
            }
            self._write_file(temporary / "manifest", canonical_json(manifest).encode())
            self._replace_bundle(temporary, bundle)
            temporary = None
            return captured_fingerprint
        except (ArtifactBundleError, OSError, ValueError, TypeError) as error:
            self.last_error = str(error)
            return None
        finally:
            if temporary is not None:
                self._remove_path(temporary)

    def restore(
        self,
        key: str,
        declared_paths: Iterable[str],
        expected_fingerprint: str,
    ) -> bool:
        """Validate, stage, and transactionally install one cached artifact set."""
        self.last_error = None
        self.last_restore_corrupt = False
        if not self.cache.enabled:
            return False
        workspace: Path | None = None
        completed = False
        try:
            declared = self._normalize_declared(declared_paths)
            bundle = self._bundle_path(key)
            manifest, entries = self._load_bundle(
                bundle, key, declared, expected_fingerprint
            )
            restore_root = self.project_root / ".eleos" / "artifact-restore"
            self._mkdir_durable(restore_root)
            self.recover_incomplete_restores(declared)
            workspace = Path(
                tempfile.mkdtemp(prefix=f"{key[:12]}-", dir=restore_root)
            )
            stage = workspace / "stage"
            stage.mkdir()
            self._materialize(stage, bundle, manifest["schema"], entries)
            staged_fingerprint = (
                artifact_snapshot_fingerprint(declared, entries)
                if manifest["schema"] == _BUNDLE_SCHEMA
                else self._fingerprint_for_schema(
                    manifest["schema"], stage, declared
                )
            )
            if staged_fingerprint != expected_fingerprint:
                raise ArtifactBundleCorrupt(
                    "Staged artifacts do not match the cached fingerprint"
                )
            self._install_transaction(
                stage,
                workspace / "backup",
                declared,
                expected_fingerprint,
                manifest["schema"],
            )
            completed = True
            return True
        except FileNotFoundError:
            return False
        except ArtifactBundleCorrupt as error:
            self.last_error = str(error)
            self.last_restore_corrupt = True
            return False
        except (ArtifactBundleError, OSError, ValueError, TypeError) as error:
            self.last_error = str(error)
            return False
        finally:
            if workspace is not None and (
                completed or not (workspace / "transaction.json").exists()
            ):
                try:
                    self._remove_workspace_durable(workspace)
                except OSError as error:
                    self.last_error = (
                        self.last_error
                        or f"Cannot clean restore workspace: {error}"
                    )

    def recover_incomplete_restores(
        self, declared_paths: Iterable[str] | None = None
    ) -> int:
        """Roll back installing transactions and finalize committed transactions."""
        scope = (
            self._normalize_declared(declared_paths)
            if declared_paths is not None
            else None
        )
        restore_root = self.project_root / ".eleos" / "artifact-restore"
        try:
            workspaces = sorted(restore_root.iterdir(), key=lambda path: path.name)
        except FileNotFoundError:
            return 0
        except OSError as error:
            raise ArtifactBundleError(
                f"Cannot inspect restore recovery directory: {error}"
            ) from error
        recovered = 0
        for workspace in workspaces:
            if workspace.is_symlink() or not workspace.is_dir():
                self._remove_workspace_durable(workspace)
                continue
            journal_path = workspace / "transaction.json"
            if not journal_path.exists():
                if self._workspace_has_backups(workspace):
                    if scope is not None:
                        continue
                    raise ArtifactBundleError(
                        f"Restore backup has no recovery journal: {workspace.name}"
                    )
                self._remove_workspace_durable(workspace)
                continue
            transaction = self._load_transaction_journal(journal_path)
            entries = transaction.entries
            if scope is not None and [entry["path"] for entry in entries] != scope:
                continue
            backup_root = workspace / "backup"
            self._ensure_real_backup_root(backup_root)
            if transaction.state == "committed":
                fingerprint = self._fingerprint_for_schema(
                    transaction.fingerprint_schema or 0,
                    self.project_root,
                    (str(entry["path"]) for entry in entries),
                )
                if fingerprint != transaction.artifact_fingerprint:
                    raise ArtifactBundleError(
                        "Committed restore artifacts no longer match the journal; "
                        f"preserving recovery evidence: {workspace.name}"
                    )
                self._remove_workspace_durable(workspace)
                recovered += 1
                continue
            for index, entry in reversed(list(enumerate(entries))):
                logical = PurePosixPath(entry["path"])
                destination = self.project_root / Path(*logical.parts)
                backup = backup_root / str(index)
                self._ensure_safe_parent(logical, durable=True)
                if self._lexists(backup):
                    self._remove_path(destination)
                    self._durable_replace(backup, destination)
                elif not entry["existed"]:
                    self._remove_path(destination)
                    self._fsync_directory(destination.parent)
            unexpected = [
                path for path in backup_root.iterdir()
            ] if backup_root.exists() else []
            if unexpected:
                raise ArtifactBundleError(
                    f"Restore transaction has unexpected backups: {workspace.name}"
                )
            self._remove_workspace_durable(workspace)
            recovered += 1
        return recovered

    def list_incomplete_restores(self) -> list[RestoreTransactionStatus]:
        """Inspect restore workspaces without mutating project or cache state."""
        restore_root = self.project_root / ".eleos" / "artifact-restore"
        try:
            workspaces = sorted(restore_root.iterdir(), key=lambda path: path.name)
        except FileNotFoundError:
            return []
        except OSError as error:
            return [RestoreTransactionStatus(
                workspace=str(restore_root),
                state="invalid",
                artifacts=(),
                backup_slots=(),
                error=f"Cannot inspect restore recovery directory: {error}",
            )]
        statuses: list[RestoreTransactionStatus] = []
        for workspace in workspaces:
            if workspace.is_symlink() or not workspace.is_dir():
                statuses.append(RestoreTransactionStatus(
                    workspace=workspace.name,
                    state="abandoned",
                    artifacts=(),
                    backup_slots=(),
                    error="Workspace is not a real directory",
                ))
                continue
            backup_slots = self._backup_slots(workspace)
            journal_path = workspace / "transaction.json"
            if not journal_path.exists():
                statuses.append(RestoreTransactionStatus(
                    workspace=workspace.name,
                    state="unresolved" if backup_slots else "abandoned",
                    artifacts=(),
                    backup_slots=backup_slots,
                    error=(
                        "Restore backup has no recovery journal"
                        if backup_slots else "Workspace has no recovery journal"
                    ),
                ))
                continue
            try:
                transaction = self._load_transaction_journal(journal_path)
            except ArtifactBundleError as error:
                statuses.append(RestoreTransactionStatus(
                    workspace=workspace.name,
                    state="invalid",
                    artifacts=(),
                    backup_slots=backup_slots,
                    error=str(error),
                ))
                continue
            statuses.append(RestoreTransactionStatus(
                workspace=workspace.name,
                state=(
                    "finalizable"
                    if transaction.state == "committed"
                    else "recoverable"
                ),
                artifacts=tuple(
                    str(entry["path"]) for entry in transaction.entries
                ),
                backup_slots=backup_slots,
            ))
        return statuses

    def recover_all_coordinated(self) -> int:
        """Acquire every known output lock, then recover under maintenance lock."""
        lock_paths = sorted({
            self.build_lock_path(status.artifacts)
            for status in self.list_incomplete_restores()
            if status.state in {"recoverable", "finalizable"} and status.artifacts
        })
        with ExitStack() as stack:
            for path in lock_paths:
                stack.enter_context(SynchronousFileLock(path))
            stack.enter_context(SynchronousFileLock(self.cache.coordination_lock_path))
            return self.recover_incomplete_restores()

    def build_lock_path(self, declared_paths: Iterable[str]) -> Path:
        """Return the shared lock domain for one exact artifact set."""
        declared = self._normalize_declared(declared_paths)
        key = self.cache.make_key("build-lock", {
            "lock_schema": 2,
            "artifacts": declared,
        })
        return self.project_root / ".eleos" / "locks" / "build" / f"{key}.lock"

    def discard(self, key: str) -> None:
        """Remove an uncommitted or corrupt bundle for a known cache key."""
        self._remove_path(self._bundle_path(key))

    def _capture_node(
        self,
        path: Path,
        logical: PurePosixPath,
        declared: tuple[PurePosixPath, ...],
        entries: list[dict[str, Any]],
    ) -> int:
        try:
            metadata = path.lstat()
        except OSError as error:
            raise ArtifactBundleError(f"Cannot inspect artifact {logical}: {error}") from error
        mode = stat.S_IMODE(metadata.st_mode)
        logical_text = logical.as_posix()
        if stat.S_ISREG(metadata.st_mode):
            digest, size = self._copy_blob(path)
            entries.append({
                "path": logical_text,
                "type": "file",
                "mode": mode,
                "size": size,
                "sha256": digest,
            })
            return size
        if stat.S_ISDIR(metadata.st_mode):
            entries.append({"path": logical_text, "type": "directory", "mode": mode})
            total = 0
            try:
                children = sorted(path.iterdir(), key=lambda child: child.name)
            except OSError as error:
                raise ArtifactBundleError(
                    f"Cannot list artifact directory {logical}: {error}"
                ) from error
            for child in children:
                total += self._capture_node(
                    child,
                    logical / child.name,
                    declared,
                    entries,
                )
            return total
        if stat.S_ISLNK(metadata.st_mode):
            target = os.readlink(path)
            if Path(target).is_absolute():
                raise ArtifactBundleError(
                    f"Absolute artifact symlink is not materializable: {logical}"
                )
            try:
                resolved = path.resolve(strict=True).relative_to(self.project_root)
            except (OSError, RuntimeError, ValueError) as error:
                raise ArtifactBundleError(
                    f"Unsafe artifact symlink {logical}: {error}"
                ) from error
            target_logical = PurePosixPath(resolved.as_posix())
            if not any(self._contains(root, target_logical) for root in declared):
                raise ArtifactBundleError(
                    f"Artifact symlink target is outside declared artifacts: {logical}"
                )
            entries.append({
                "path": logical_text,
                "type": "symlink",
                "mode": mode,
                "target": target.replace(os.sep, "/"),
            })
            return 0
        raise ArtifactBundleError(
            f"Unsupported artifact type at {logical}: mode {metadata.st_mode:o}"
        )

    def _copy_blob(self, path: Path) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        temporary_root = self.cache.blob_root
        temporary_root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".blob-", dir=temporary_root
        )
        try:
            with path.open("rb") as source, os.fdopen(descriptor, "wb") as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            hexadecimal = digest.hexdigest()
            destination = self.cache.blob_path(hexadecimal)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                try:
                    self._verify_blob(destination, hexadecimal, size)
                except ArtifactBundleCorrupt:
                    os.replace(temporary_name, destination)
                else:
                    os.unlink(temporary_name)
            else:
                os.replace(temporary_name, destination)
            return hexadecimal, size
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def _load_bundle(
        self,
        bundle: Path,
        key: str,
        declared: list[str],
        expected_fingerprint: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            metadata = bundle.lstat()
        except FileNotFoundError:
            raise
        except OSError as error:
            raise ArtifactBundleCorrupt(f"Cannot inspect artifact bundle: {error}") from error
        if not stat.S_ISDIR(metadata.st_mode):
            raise ArtifactBundleCorrupt("Artifact bundle is not a directory")
        manifest_path = bundle / "manifest"
        try:
            if manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
                raise ArtifactBundleCorrupt("Artifact manifest exceeds size limit")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ArtifactBundleCorrupt("Artifact manifest is missing")
        except (OSError, json.JSONDecodeError, TypeError) as error:
            raise ArtifactBundleCorrupt(f"Invalid artifact manifest: {error}") from error
        if not isinstance(manifest, dict):
            raise ArtifactBundleCorrupt("Artifact manifest is not an object")
        schema = manifest.get("schema")
        if (
            schema not in {
                _LEGACY_BUNDLE_SCHEMA,
                _GLOBAL_CAS_BUNDLE_SCHEMA,
                _BUNDLE_SCHEMA,
            }
            or manifest.get("key") != key
            or manifest.get("declared") != declared
            or manifest.get("artifact_fingerprint") != expected_fingerprint
        ):
            raise ArtifactBundleCorrupt("Artifact manifest identity mismatch")
        raw_entries = manifest.get("entries")
        if not isinstance(raw_entries, list) or not raw_entries:
            raise ArtifactBundleCorrupt("Artifact manifest has no entries")
        entries = self._validate_entries(
            raw_entries,
            declared,
            bundle / "blobs" if schema == _LEGACY_BUNDLE_SCHEMA else None,
            verify_blob_content=schema != _BUNDLE_SCHEMA,
        )
        total_file_bytes = manifest.get("total_file_bytes")
        if (
            isinstance(total_file_bytes, bool)
            or not isinstance(total_file_bytes, int)
            or total_file_bytes < 0
            or total_file_bytes
            != sum(entry.get("size", 0) for entry in entries if entry["type"] == "file")
        ):
            raise ArtifactBundleCorrupt("Artifact manifest byte count mismatch")
        if (
            schema == _BUNDLE_SCHEMA
            and artifact_snapshot_fingerprint(declared, entries)
            != expected_fingerprint
        ):
            raise ArtifactBundleCorrupt("Artifact snapshot fingerprint mismatch")
        return manifest, entries

    def _validate_entries(
        self,
        raw_entries: list[Any],
        declared_strings: list[str],
        legacy_blobs: Path | None,
        *,
        verify_blob_content: bool,
    ) -> list[dict[str, Any]]:
        declared = tuple(PurePosixPath(path) for path in declared_strings)
        entries: list[dict[str, Any]] = []
        types: dict[PurePosixPath, str] = {}
        expected_blobs: set[str] = set()
        for raw in raw_entries:
            if not isinstance(raw, dict):
                raise ArtifactBundleCorrupt("Artifact entry is not an object")
            path_text = raw.get("path")
            kind = raw.get("type")
            if not isinstance(path_text, str) or not path_text:
                raise ArtifactBundleCorrupt("Artifact entry has an invalid path")
            path = PurePosixPath(path_text)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != path_text
                or not any(self._contains(root, path) for root in declared)
                or path in types
            ):
                raise ArtifactBundleCorrupt(f"Unsafe or duplicate artifact path: {path_text}")
            if kind not in {"file", "directory", "symlink"}:
                raise ArtifactBundleCorrupt(f"Invalid artifact type at {path_text}")
            types[path] = kind
            entry = dict(raw)
            mode = raw.get("mode")
            if isinstance(mode, bool) or not isinstance(mode, int) or not 0 <= mode <= 0o7777:
                raise ArtifactBundleCorrupt(f"Invalid artifact mode at {path_text}")
            if kind == "file":
                digest = raw.get("sha256")
                size = raw.get("size")
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)
                    or isinstance(size, bool)
                    or not isinstance(size, int)
                    or size < 0
                ):
                    raise ArtifactBundleCorrupt(f"Invalid file metadata at {path_text}")
                blob = (
                    legacy_blobs / digest
                    if legacy_blobs is not None
                    else self.cache.blob_path(digest)
                )
                if verify_blob_content:
                    self._verify_blob(blob, digest, size)
                else:
                    self._verify_blob_metadata(blob, size)
                expected_blobs.add(digest)
            elif kind == "symlink":
                target = raw.get("target")
                if not isinstance(target, str) or not target or PurePosixPath(target).is_absolute():
                    raise ArtifactBundleCorrupt(f"Invalid symlink target at {path_text}")
                target_path = PurePosixPath(posixpath.normpath((path.parent / target).as_posix()))
                if ".." in target_path.parts or not any(
                    self._contains(root, target_path) for root in declared
                ):
                    raise ArtifactBundleCorrupt(
                        f"Symlink target escapes declared artifacts at {path_text}"
                    )
            entries.append(entry)

        for root in declared:
            if root not in types:
                raise ArtifactBundleCorrupt(f"Declared artifact is absent: {root}")
        for path, kind in types.items():
            containing_root = next(root for root in declared if self._contains(root, path))
            if path != containing_root and types.get(path.parent) != "directory":
                raise ArtifactBundleCorrupt(
                    f"Artifact entry has no directory parent: {path}"
                )
            if kind == "symlink":
                target = str(next(entry for entry in entries if entry["path"] == path.as_posix())["target"])
                target_path = PurePosixPath(
                    posixpath.normpath((path.parent / target).as_posix())
                )
                if target_path not in types:
                    raise ArtifactBundleCorrupt(
                        f"Artifact symlink target is absent: {path}"
                    )
        if legacy_blobs is not None:
            try:
                actual_blobs = {
                    path.name for path in legacy_blobs.iterdir()
                    if path.is_file() and not path.is_symlink()
                }
            except OSError as error:
                raise ArtifactBundleCorrupt(
                    f"Cannot inspect artifact blobs: {error}"
                ) from error
            if actual_blobs != expected_blobs:
                raise ArtifactBundleCorrupt("Artifact blob inventory mismatch")
        return entries

    @staticmethod
    def _verify_blob_metadata(path: Path, expected_size: int) -> None:
        try:
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != expected_size:
                raise ArtifactBundleCorrupt(f"Artifact blob metadata mismatch: {path.name}")
        except OSError as error:
            raise ArtifactBundleCorrupt(f"Cannot read artifact blob: {path.name}") from error

    @classmethod
    def _verify_blob(cls, path: Path, expected_digest: str, expected_size: int) -> None:
        cls._verify_blob_metadata(path, expected_size)
        try:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as error:
            raise ArtifactBundleCorrupt(f"Cannot read artifact blob: {path.name}") from error
        if digest.hexdigest() != expected_digest:
            raise ArtifactBundleCorrupt(f"Artifact blob hash mismatch: {path.name}")

    @classmethod
    def _copy_verified_blob(
        cls,
        source: Path,
        destination: Path,
        expected_digest: str,
        expected_size: int,
    ) -> None:
        cls._verify_blob_metadata(source, expected_size)
        digest = hashlib.sha256()
        size = 0
        try:
            with source.open("rb") as source_handle, destination.open("wb") as target:
                for chunk in iter(lambda: source_handle.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    target.write(chunk)
        except OSError as error:
            raise ArtifactBundleCorrupt(
                f"Cannot stage artifact blob: {source.name}"
            ) from error
        if size != expected_size or digest.hexdigest() != expected_digest:
            raise ArtifactBundleCorrupt(
                f"Artifact blob changed while staging: {source.name}"
            )

    def _materialize(
        self,
        stage: Path,
        bundle: Path,
        schema: int,
        entries: list[dict[str, Any]],
    ) -> None:
        directories = sorted(
            (entry for entry in entries if entry["type"] == "directory"),
            key=lambda entry: len(PurePosixPath(entry["path"]).parts),
        )
        for entry in directories:
            destination = stage / Path(*PurePosixPath(entry["path"]).parts)
            destination.mkdir(parents=True, exist_ok=False)
        for entry in entries:
            logical = PurePosixPath(entry["path"])
            destination = stage / Path(*logical.parts)
            if entry["type"] == "file":
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = (
                    bundle / "blobs" / entry["sha256"]
                    if schema == _LEGACY_BUNDLE_SCHEMA
                    else self.cache.blob_path(entry["sha256"])
                )
                if schema == _BUNDLE_SCHEMA:
                    self._copy_verified_blob(
                        source,
                        destination,
                        entry["sha256"],
                        entry["size"],
                    )
                else:
                    shutil.copyfile(source, destination)
                destination.chmod(entry["mode"])
            elif entry["type"] == "symlink":
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(entry["target"])
        for entry in reversed(directories):
            destination = stage / Path(*PurePosixPath(entry["path"]).parts)
            destination.chmod(entry["mode"])
        self._fsync_tree(stage)

    def _install_transaction(
        self,
        stage: Path,
        backup_root: Path,
        declared: list[str],
        expected_fingerprint: str,
        schema: int,
    ) -> None:
        backup_root.mkdir()
        transaction_entries: list[dict[str, object]] = []
        for index, logical_text in enumerate(declared):
            logical = PurePosixPath(logical_text)
            self._ensure_safe_parent(logical, durable=True)
            destination = self.project_root / Path(*logical.parts)
            transaction_entries.append({
                "path": logical_text,
                "backup": str(index),
                "existed": self._lexists(destination),
            })
        journal = {
            "schema": _TRANSACTION_SCHEMA,
            "state": "installing",
            "artifact_fingerprint": expected_fingerprint,
            "fingerprint_schema": schema,
            "entries": transaction_entries,
        }
        journal_path = backup_root.parent / "transaction.json"
        self._write_transaction_journal(journal_path, journal)
        moved: list[tuple[Path, Path, bool]] = []
        commit_started = False
        try:
            for index, entry in enumerate(transaction_entries):
                logical_text = str(entry["path"])
                logical = PurePosixPath(logical_text)
                source = stage / Path(*logical.parts)
                destination = self.project_root / Path(*logical.parts)
                backup = backup_root / str(index)
                existed = bool(entry["existed"])
                if existed:
                    self._durable_replace(destination, backup)
                try:
                    self._durable_replace(source, destination)
                except BaseException:
                    self._remove_path(destination)
                    self._fsync_directory(destination.parent)
                    if existed:
                        self._durable_replace(backup, destination)
                    raise
                moved.append((destination, backup, existed))
            if self._fingerprint_for_schema(
                schema, self.project_root, declared
            ) != expected_fingerprint:
                raise ArtifactBundleError(
                    "Installed artifacts do not match the cached fingerprint"
                )
            commit_started = True
            committed_journal = dict(journal)
            committed_journal["state"] = "committed"
            self._write_transaction_journal(journal_path, committed_journal)
        except BaseException:
            if commit_started:
                raise
            for destination, backup, existed in reversed(moved):
                self._remove_path(destination)
                self._fsync_directory(destination.parent)
                if existed:
                    self._durable_replace(backup, destination)
            self._remove_transaction_journal(journal_path)
            raise

    def _ensure_safe_parent(
        self, logical: PurePosixPath, *, durable: bool = False
    ) -> None:
        current = self.project_root
        for part in logical.parts[:-1]:
            current = current / part
            try:
                metadata = current.lstat()
            except FileNotFoundError:
                current.mkdir()
                metadata = current.lstat()
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                raise ArtifactBundleError(
                    f"Artifact parent is not a real project directory: {logical}"
                )
            if durable:
                self._fsync_directory(current)
                self._fsync_directory(current.parent)

    def _normalize_declared(self, paths: Iterable[str]) -> list[str]:
        normalized: list[PurePosixPath] = []
        for raw in sorted(set(paths)):
            path = Path(raw)
            if not raw or path.is_absolute() or ".." in path.parts or path == Path("."):
                raise ArtifactBundleError(f"Unsafe declared artifact path: {raw}")
            logical = PurePosixPath(path.as_posix())
            if any(
                self._contains(existing, logical) or self._contains(logical, existing)
                for existing in normalized
            ):
                raise ArtifactBundleError(f"Overlapping declared artifact path: {raw}")
            self._ensure_safe_parent(logical)
            normalized.append(logical)
        if not normalized:
            raise ArtifactBundleError("No artifacts were declared")
        return [path.as_posix() for path in normalized]

    @staticmethod
    def _fingerprint_for_schema(
        schema: int, root: Path, declared: Iterable[str]
    ) -> str | None:
        if schema == _BUNDLE_SCHEMA:
            return artifact_fingerprint_v2(root, declared)
        return artifact_fingerprint(root, declared)

    def _bundle_path(self, key: str) -> Path:
        return self.cache.attachment_path(self.namespace, key, "artifacts")

    @staticmethod
    def _contains(root: PurePosixPath, path: PurePosixPath) -> bool:
        return path == root or root in path.parents

    @staticmethod
    def _lexists(path: Path) -> bool:
        return path.exists() or path.is_symlink()

    @classmethod
    def _replace_bundle(cls, temporary: Path, destination: Path) -> None:
        previous: Path | None = None
        if cls._lexists(destination):
            previous = destination.with_name(
                f".{destination.name}.previous-{uuid.uuid4().hex}"
            )
            os.replace(destination, previous)
        try:
            os.replace(temporary, destination)
        except BaseException:
            if previous is not None:
                os.replace(previous, destination)
            raise
        if previous is not None:
            cls._remove_path(previous)

    @staticmethod
    def _write_file(path: Path, content: bytes) -> None:
        with path.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        if os.name != "posix":
            return
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _fsync_tree(self, root: Path) -> None:
        if os.name != "posix":
            return
        directories: list[Path] = []
        for current_root, directory_names, file_names in os.walk(
            root, topdown=True, followlinks=False
        ):
            current = Path(current_root)
            directories.append(current)
            for name in file_names:
                path = current / name
                if path.is_symlink():
                    continue
                descriptor = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            directory_names[:] = [
                name for name in directory_names
                if not (current / name).is_symlink()
            ]
        for directory in reversed(directories):
            self._fsync_directory(directory)

    def _mkdir_durable(self, path: Path) -> None:
        try:
            relative = path.relative_to(self.project_root)
        except ValueError as error:
            raise ArtifactBundleError(
                f"Durable directory is outside the project: {path}"
            ) from error
        current = self.project_root
        for part in relative.parts:
            current = current / part
            created = False
            try:
                metadata = current.lstat()
            except FileNotFoundError:
                current.mkdir()
                metadata = current.lstat()
                created = True
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                raise ArtifactBundleError(
                    f"Restore state parent is not a real project directory: {current}"
                )
            if created:
                self._fsync_directory(current)
                self._fsync_directory(current.parent)

    def _durable_replace(self, source: Path, destination: Path) -> None:
        os.replace(source, destination)
        for parent in dict.fromkeys((destination.parent, source.parent)):
            self._fsync_directory(parent)

    def _write_transaction_journal(
        self, path: Path, journal: dict[str, object]
    ) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".transaction-", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(canonical_json(journal).encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
            self._fsync_directory(path.parent)
            self._fsync_directory(path.parent.parent)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def _remove_transaction_journal(self, path: Path) -> None:
        path.unlink(missing_ok=True)
        self._fsync_directory(path.parent)

    def _remove_workspace_durable(self, workspace: Path) -> None:
        if not self._lexists(workspace):
            return
        if workspace.is_symlink() or not workspace.is_dir():
            self._remove_path(workspace)
            self._fsync_directory(workspace.parent)
            return
        journal_path = workspace / "transaction.json"
        for child in list(workspace.iterdir()):
            if child != journal_path:
                self._remove_path(child)
        self._fsync_directory(workspace)
        journal_path.unlink(missing_ok=True)
        self._fsync_directory(workspace)
        workspace.rmdir()
        self._fsync_directory(workspace.parent)

    def _load_transaction_journal(self, path: Path) -> _RestoreTransaction:
        try:
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode):
                raise ArtifactBundleError(
                    "Restore transaction journal is not a regular file"
                )
            if metadata.st_size > _MAX_TRANSACTION_BYTES:
                raise ArtifactBundleError("Restore transaction journal is too large")
            journal = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError) as error:
            raise ArtifactBundleError(
                f"Invalid restore transaction journal: {error}"
            ) from error
        if not isinstance(journal, dict):
            raise ArtifactBundleError("Invalid restore transaction journal structure")
        schema = journal.get("schema")
        if (
            schema not in {_LEGACY_TRANSACTION_SCHEMA, _TRANSACTION_SCHEMA}
            or not isinstance(journal.get("entries"), list)
            or not journal["entries"]
        ):
            raise ArtifactBundleError("Invalid restore transaction journal structure")
        if schema == _LEGACY_TRANSACTION_SCHEMA:
            state = "installing"
            artifact_fingerprint = None
            fingerprint_schema = None
        else:
            state = journal.get("state")
            artifact_fingerprint = journal.get("artifact_fingerprint")
            fingerprint_schema = journal.get("fingerprint_schema")
            if (
                state not in {"installing", "committed"}
                or not isinstance(artifact_fingerprint, str)
                or len(artifact_fingerprint) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in artifact_fingerprint
                )
                or fingerprint_schema not in {
                    _LEGACY_BUNDLE_SCHEMA,
                    _GLOBAL_CAS_BUNDLE_SCHEMA,
                    _BUNDLE_SCHEMA,
                }
            ):
                raise ArtifactBundleError(
                    "Invalid restore transaction state or fingerprint"
                )
        result: list[dict[str, object]] = []
        paths: list[PurePosixPath] = []
        for index, raw in enumerate(journal["entries"]):
            if not isinstance(raw, dict):
                raise ArtifactBundleError("Invalid restore transaction entry")
            path_text = raw.get("path")
            logical = PurePosixPath(path_text) if isinstance(path_text, str) else None
            if (
                logical is None
                or not path_text
                or logical.is_absolute()
                or ".." in logical.parts
                or logical.as_posix() != path_text
                or raw.get("backup") != str(index)
                or not isinstance(raw.get("existed"), bool)
                or any(
                    logical == existing
                    or existing in logical.parents
                    or logical in existing.parents
                    for existing in paths
                )
            ):
                raise ArtifactBundleError("Unsafe restore transaction entry")
            paths.append(logical)
            result.append({"path": path_text, "existed": raw["existed"]})
        return _RestoreTransaction(
            state=state,
            entries=tuple(result),
            artifact_fingerprint=artifact_fingerprint,
            fingerprint_schema=fingerprint_schema,
        )

    @classmethod
    def _workspace_has_backups(cls, workspace: Path) -> bool:
        backup_root = workspace / "backup"
        try:
            metadata = backup_root.lstat()
            if not stat.S_ISDIR(metadata.st_mode):
                return True
            return any(cls._lexists(path) for path in backup_root.iterdir())
        except FileNotFoundError:
            return False
        except OSError:
            return True

    @classmethod
    def _backup_slots(cls, workspace: Path) -> tuple[str, ...]:
        backup_root = workspace / "backup"
        try:
            metadata = backup_root.lstat()
            if not stat.S_ISDIR(metadata.st_mode):
                return ("<unsafe-backup-root>",)
            return tuple(sorted(
                path.name for path in backup_root.iterdir() if cls._lexists(path)
            ))
        except (FileNotFoundError, OSError):
            return ()

    @staticmethod
    def _ensure_real_backup_root(backup_root: Path) -> None:
        try:
            metadata = backup_root.lstat()
        except FileNotFoundError:
            return
        except OSError as error:
            raise ArtifactBundleError(
                f"Cannot inspect restore backup directory: {error}"
            ) from error
        if not stat.S_ISDIR(metadata.st_mode):
            raise ArtifactBundleError(
                "Restore backup path is not a real directory"
            )

    @staticmethod
    def _remove_path(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
