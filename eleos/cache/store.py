"""Small, dependency-free, content-addressed JSON cache.

Cache correctness comes from canonical keys and project content digests, not
timestamps. Writes are atomic and corrupt entries degrade to cache misses.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from eleos.cache.locking import SynchronousFileLock


CACHE_SCHEMA_VERSION = 1
_MAX_ARTIFACT_MANIFEST_BYTES = 16 * 1024 * 1024
_IGNORED_PARTS = {".eleos", ".git", ".hg", ".svn", "__pycache__", "node_modules"}
_IGNORED_PREFIXES = ((".eleos", "build"), (".eleos", "cache"))


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    corruptions: int = 0


@dataclass(frozen=True)
class CacheMaintenanceResult:
    removed_entries: int
    removed_bytes: int
    remaining_entries: int
    remaining_bytes: int


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def content_key(namespace: str, material: Any) -> str:
    payload = canonical_json(
        {"schema": CACHE_SCHEMA_VERSION, "namespace": namespace, "material": material}
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def project_digest(root: Path, paths: Iterable[str] | None = None) -> str:
    """Hash relevant project inputs deterministically.

    Explicit paths are preferred for adapter plans. The project-wide fallback
    includes source, build metadata, lockfiles, and text configuration while
    excluding Eleos artifacts and common generated directories.
    """
    root = root.resolve()
    if paths is None:
        candidates = (path for path in root.rglob("*") if path.is_file())
    else:
        candidates = ((root / path).resolve() for path in paths)

    digest = hashlib.sha256()
    for path in sorted(set(candidates), key=str):
        try:
            rel = path.relative_to(root)
        except ValueError:
            continue
        if any(part in _IGNORED_PARTS for part in rel.parts):
            continue
        if any(rel.parts[: len(prefix)] == prefix for prefix in _IGNORED_PREFIXES):
            continue
        if not path.is_file():
            continue
        digest.update(str(rel).replace(os.sep, "/").encode("utf-8"))
        digest.update(b"\0")
        try:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        except (OSError, PermissionError):
            continue
        digest.update(b"\0")
    return digest.hexdigest()


def artifact_fingerprint(root: Path, paths: Iterable[str]) -> str | None:
    """Fingerprint declared build artifacts and safe project-local symlinks.

    Returns ``None`` when no artifacts are declared or when any artifact cannot
    be inspected safely. Callers must treat that as insufficient cache evidence.
    """
    root = root.resolve()
    declared = sorted(set(paths))
    if not declared:
        return None

    digest = hashlib.sha256()
    digest.update(b"eleos-artifacts-v1\0")

    def record(
        path: Path,
        logical_path: str,
        ancestors: frozenset[tuple[int, int]] = frozenset(),
    ) -> bool:
        try:
            metadata = path.lstat()
        except OSError:
            return False
        node_id = (metadata.st_dev, metadata.st_ino)
        if node_id in ancestors:
            digest.update(b"cycle\0")
            digest.update(logical_path.encode("utf-8"))
            digest.update(b"\0")
            return True
        descendants = ancestors | {node_id}
        digest.update(logical_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.S_IMODE(metadata.st_mode)).encode("ascii"))
        digest.update(b"\0")

        if stat.S_ISLNK(metadata.st_mode):
            try:
                target = os.readlink(path)
            except OSError:
                return False
            digest.update(b"symlink\0")
            digest.update(target.encode("utf-8", errors="surrogateescape"))
            digest.update(b"\0")
            try:
                resolved_target = path.resolve(strict=True)
                target_relative = resolved_target.relative_to(root)
            except (OSError, RuntimeError, ValueError):
                return False
            target_logical = str(target_relative).replace(os.sep, "/")
            return record(
                resolved_target,
                f"{logical_path}=>{target_logical}",
                descendants,
            )

        if stat.S_ISREG(metadata.st_mode):
            digest.update(b"file\0")
            try:
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
            except OSError:
                return False
            digest.update(b"\0")
            return True

        if stat.S_ISDIR(metadata.st_mode):
            digest.update(b"directory\0")
            try:
                children = sorted(path.iterdir(), key=lambda child: child.name)
            except OSError:
                return False
            for child in children:
                child_logical = f"{logical_path.rstrip('/')}/{child.name}"
                if not record(child, child_logical, descendants):
                    return False
            return True

        digest.update(b"other\0")
        digest.update(str(metadata.st_size).encode("ascii"))
        digest.update(b"\0")
        return True

    for declared_path in declared:
        relative = Path(declared_path)
        if relative.is_absolute():
            return None
        candidate = Path(os.path.abspath(root / relative))
        try:
            logical = candidate.relative_to(root)
        except ValueError:
            return None
        logical_text = str(logical).replace(os.sep, "/")
        if not record(candidate, logical_text):
            return None
    return digest.hexdigest()


def artifact_snapshot_fingerprint(
    declared_paths: Iterable[str], entries: Iterable[dict[str, Any]]
) -> str:
    """Hash a schema-2 logical artifact snapshot without rereading file bytes."""
    declared = sorted(set(declared_paths))
    semantic_entries: list[dict[str, Any]] = []
    for entry in entries:
        semantic: dict[str, Any] = {
            "path": entry["path"],
            "type": entry["type"],
            "mode": entry["mode"],
        }
        if entry["type"] == "file":
            semantic["size"] = entry["size"]
            semantic["sha256"] = entry["sha256"]
        elif entry["type"] == "symlink":
            semantic["target"] = entry["target"]
        semantic_entries.append(semantic)
    payload = canonical_json({
        "schema": 2,
        "declared": declared,
        "entries": sorted(semantic_entries, key=lambda item: item["path"]),
    })
    return hashlib.sha256(
        b"eleos-artifact-snapshot-v2\0" + payload.encode("utf-8")
    ).hexdigest()


def artifact_fingerprint_v2(root: Path, paths: Iterable[str]) -> str | None:
    """Build the manifest-defined fingerprint used by schema-3 bundles."""
    root = root.resolve()
    declared: list[PurePosixPath] = []
    for raw in sorted(set(paths)):
        path = Path(raw)
        if not raw or path.is_absolute() or ".." in path.parts or path == Path("."):
            return None
        logical = PurePosixPath(path.as_posix())
        if any(
            logical == existing
            or existing in logical.parents
            or logical in existing.parents
            for existing in declared
        ):
            return None
        current = root
        for part in logical.parts[:-1]:
            current = current / part
            try:
                metadata = current.lstat()
            except OSError:
                return None
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                return None
        declared.append(logical)
    if not declared:
        return None

    entries: list[dict[str, Any]] = []

    def record(path: Path, logical: PurePosixPath) -> bool:
        try:
            metadata = path.lstat()
        except OSError:
            return False
        mode = stat.S_IMODE(metadata.st_mode)
        logical_text = logical.as_posix()
        if stat.S_ISREG(metadata.st_mode):
            digest = hashlib.sha256()
            size = 0
            try:
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                        size += len(chunk)
            except OSError:
                return False
            entries.append({
                "path": logical_text,
                "type": "file",
                "mode": mode,
                "size": size,
                "sha256": digest.hexdigest(),
            })
            return True
        if stat.S_ISDIR(metadata.st_mode):
            entries.append({
                "path": logical_text,
                "type": "directory",
                "mode": mode,
            })
            try:
                children = sorted(path.iterdir(), key=lambda child: child.name)
            except OSError:
                return False
            return all(record(child, logical / child.name) for child in children)
        if stat.S_ISLNK(metadata.st_mode):
            try:
                target = os.readlink(path)
                if Path(target).is_absolute():
                    return False
                resolved = path.resolve(strict=True).relative_to(root)
            except (OSError, RuntimeError, ValueError):
                return False
            target_logical = PurePosixPath(resolved.as_posix())
            if not any(
                target_logical == declared_root
                or declared_root in target_logical.parents
                for declared_root in declared
            ):
                return False
            entries.append({
                "path": logical_text,
                "type": "symlink",
                "mode": mode,
                "target": target.replace(os.sep, "/"),
            })
            return True
        return False

    for logical in declared:
        if not record(root / Path(*logical.parts), logical):
            return None
    return artifact_snapshot_fingerprint(
        (path.as_posix() for path in declared), entries
    )


class PersistentCache:
    """Namespaced JSON cache rooted at `.eleos/cache` by default."""

    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = root.resolve()
        self.enabled = enabled
        self.stats = CacheStats()

    def make_key(self, namespace: str, material: Any) -> str:
        return content_key(namespace, material)

    @property
    def coordination_lock_path(self) -> Path:
        """Lock shared by bundle commits/restores and destructive maintenance."""
        return self.root.parent / "locks" / f"{self.root.name}-maintenance.lock"

    def entry_lock_path(self, namespace: str, key: str) -> Path:
        """Return a stable per-key lock path for single-flight cache producers."""
        if (
            len(key) != 64
            or any(char not in "0123456789abcdef" for char in key)
        ):
            raise ValueError("Unsafe cache lock key")
        safe_namespace = "".join(
            char if char.isalnum() or char in "-_" else "_" for char in namespace
        )
        return self.root.parent / "locks" / "cache-keys" / safe_namespace / f"{key}.lock"

    @property
    def blob_root(self) -> Path:
        """Cache-wide content-addressed build artifact storage."""
        return self.root / "_cas" / "sha256"

    def blob_path(self, digest: str) -> Path:
        """Resolve one validated SHA-256 blob path inside the cache CAS."""
        if (
            len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("Unsafe cache blob digest")
        return self.blob_root / digest[:2] / digest

    def get(
        self,
        namespace: str,
        material: Any,
        validator: Callable[[Any], bool] | None = None,
    ) -> Any | None:
        if not self.enabled:
            self.stats.misses += 1
            return None
        path = self._entry_path(namespace, self.make_key(namespace, material))
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            if envelope.get("schema") != CACHE_SCHEMA_VERSION:
                self.stats.misses += 1
                return None
            value = envelope["value"]
            if validator is not None and not validator(value):
                self.stats.misses += 1
                return None
            self.stats.hits += 1
            return value
        except FileNotFoundError:
            self.stats.misses += 1
            return None
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            self.stats.corruptions += 1
            self.stats.misses += 1
            return None

    def peek(
        self,
        namespace: str,
        material: Any,
        validator: Callable[[Any], bool] | None = None,
    ) -> Any | None:
        """Read an entry without changing hit/miss/corruption counters."""
        if not self.enabled:
            return None
        path = self._entry_path(namespace, self.make_key(namespace, material))
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            if envelope.get("schema") != CACHE_SCHEMA_VERSION:
                return None
            value = envelope["value"]
            if validator is not None and not validator(value):
                return None
            return value
        except (FileNotFoundError, OSError, json.JSONDecodeError, KeyError, TypeError):
            return None

    def put(self, namespace: str, material: Any, value: Any) -> str | None:
        if not self.enabled:
            return None
        key = self.make_key(namespace, material)
        path = self._entry_path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "schema": CACHE_SCHEMA_VERSION,
            "key": key,
            "value": value,
        }
        encoded = canonical_json(envelope)
        fd, temp_name = tempfile.mkstemp(prefix=f".{key}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        self.stats.writes += 1
        return key

    def summary(self) -> dict[str, Any]:
        """Return entry counts and disk usage grouped by namespace."""
        namespaces: dict[str, dict[str, int]] = {}
        entries_by_namespace: dict[str, int] = {}
        for namespace, _path in self._entries():
            entries_by_namespace[namespace] = entries_by_namespace.get(namespace, 0) + 1
        if self.root.exists():
            for namespace_dir in sorted(self.root.iterdir()):
                if not namespace_dir.is_dir() or namespace_dir.name == "_cas":
                    continue
                size = sum(
                    self._path_size(path)
                    for path in namespace_dir.iterdir()
                )
                namespaces[namespace_dir.name] = {
                    "entries": entries_by_namespace.get(namespace_dir.name, 0),
                    "bytes": size,
                }
        blob_bytes = self._path_size(self.blob_root)
        if blob_bytes:
            build = namespaces.setdefault("build", {"entries": 0, "bytes": 0})
            build["bytes"] += blob_bytes
        total_entries = sum(bucket["entries"] for bucket in namespaces.values())
        total_bytes = sum(bucket["bytes"] for bucket in namespaces.values())
        return {
            "root": str(self.root),
            "entries": total_entries,
            "bytes": total_bytes,
            "namespaces": dict(sorted(namespaces.items())),
        }

    def clear(self, namespace: str | None = None) -> CacheMaintenanceResult:
        """Delete cache entries, optionally limited to one namespace."""
        with SynchronousFileLock(self.coordination_lock_path):
            return self._clear_unlocked(namespace)

    def _clear_unlocked(self, namespace: str | None) -> CacheMaintenanceResult:
        result = self._remove_entries(
            [path for entry_namespace, path in self._entries() if namespace is None or entry_namespace == namespace]
        )
        orphan_bytes = self._cleanup_orphan_attachments(namespace)
        blob_bytes = (
            self._cleanup_unreferenced_blobs()
            if namespace is None or namespace == "build"
            else 0
        )
        remaining = self.summary()
        return CacheMaintenanceResult(
            removed_entries=result.removed_entries,
            removed_bytes=result.removed_bytes + orphan_bytes + blob_bytes,
            remaining_entries=remaining["entries"],
            remaining_bytes=remaining["bytes"],
        )

    def prune(
        self,
        *,
        max_bytes: int | None = None,
        max_age_s: float | None = None,
        namespace: str | None = None,
    ) -> CacheMaintenanceResult:
        """Remove expired entries, then oldest entries until under max_bytes."""
        with SynchronousFileLock(self.coordination_lock_path):
            return self._prune_unlocked(
                max_bytes=max_bytes,
                max_age_s=max_age_s,
                namespace=namespace,
            )

    def _prune_unlocked(
        self,
        *,
        max_bytes: int | None,
        max_age_s: float | None,
        namespace: str | None,
    ) -> CacheMaintenanceResult:
        removed_entries = 0
        removed_bytes = self._cleanup_orphan_attachments(namespace)
        manages_blobs = namespace is None or namespace == "build"
        if manages_blobs:
            removed_bytes += self._cleanup_unreferenced_blobs()
        entries: list[tuple[Path, float]] = []
        for entry_namespace, path in self._entries():
            if namespace is not None and entry_namespace != namespace:
                continue
            try:
                metadata = path.stat()
            except OSError:
                continue
            entries.append((path, metadata.st_mtime))

        now = time.time()
        selected: set[Path] = set()
        if max_age_s is not None:
            selected.update(path for path, modified in entries if now - modified > max_age_s)

        if selected:
            result = self._remove_entries(sorted(selected))
            removed_entries += result.removed_entries
            removed_bytes += result.removed_bytes
            if manages_blobs:
                removed_bytes += self._cleanup_unreferenced_blobs()

        if max_bytes is not None:
            for path, _modified in sorted(entries, key=lambda entry: entry[1]):
                if self._scope_bytes(namespace) <= max_bytes:
                    break
                if path in selected:
                    continue
                result = self._remove_entries([path])
                removed_entries += result.removed_entries
                removed_bytes += result.removed_bytes
                if manages_blobs:
                    removed_bytes += self._cleanup_unreferenced_blobs()

        remaining = self.summary()
        return CacheMaintenanceResult(
            removed_entries=removed_entries,
            removed_bytes=removed_bytes,
            remaining_entries=remaining["entries"],
            remaining_bytes=remaining["bytes"],
        )

    def _scope_bytes(self, namespace: str | None) -> int:
        summary = self.summary()
        if namespace is None:
            return summary["bytes"]
        return summary["namespaces"].get(namespace, {}).get("bytes", 0)

    def _entries(self) -> list[tuple[str, Path]]:
        if not self.root.exists():
            return []
        result: list[tuple[str, Path]] = []
        for namespace_dir in sorted(self.root.iterdir()):
            if not namespace_dir.is_dir():
                continue
            for path in namespace_dir.glob("*/*.json"):
                if path.is_file():
                    result.append((namespace_dir.name, path))
        return result

    def _remove_entries(self, paths: Iterable[Path]) -> CacheMaintenanceResult:
        removed_entries = 0
        removed_bytes = 0
        for path in paths:
            try:
                size = self._entry_size(path)
                for attachment in self._attachment_paths(path):
                    self._remove_path(attachment)
                path.unlink()
            except FileNotFoundError:
                continue
            removed_entries += 1
            removed_bytes += size
        remaining = self.summary()
        return CacheMaintenanceResult(
            removed_entries=removed_entries,
            removed_bytes=removed_bytes,
            remaining_entries=remaining["entries"],
            remaining_bytes=remaining["bytes"],
        )

    def _entry_path(self, namespace: str, key: str) -> Path:
        safe_namespace = "".join(
            char if char.isalnum() or char in "-_" else "_" for char in namespace
        )
        return self.root / safe_namespace / key[:2] / f"{key}.json"

    def attachment_path(self, namespace: str, key: str, suffix: str) -> Path:
        """Return a cache-owned path whose lifecycle follows one JSON entry."""
        if (
            len(key) != 64
            or any(char not in "0123456789abcdef" for char in key)
        ):
            raise ValueError("Unsafe cache attachment key")
        if not suffix or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for char in suffix):
            raise ValueError(f"Unsafe cache attachment suffix: {suffix}")
        entry = self._entry_path(namespace, key)
        return entry.with_name(f"{key}.{suffix}")

    def _entry_size(self, path: Path) -> int:
        return self._path_size(path) + sum(
            self._path_size(attachment)
            for attachment in self._attachment_paths(path)
        )

    @staticmethod
    def _path_size(path: Path) -> int:
        try:
            if path.is_dir() and not path.is_symlink():
                return sum(
                    child.stat().st_size
                    for child in path.rglob("*")
                    if child.is_file() and not child.is_symlink()
                )
            return path.lstat().st_size
        except OSError:
            return 0

    @staticmethod
    def _attachment_paths(entry: Path) -> list[Path]:
        return sorted(
            path for path in entry.parent.glob(f"{entry.stem}.*")
            if path != entry
        )

    @staticmethod
    def _remove_path(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)

    def _cleanup_orphan_attachments(self, namespace: str | None) -> int:
        removed_bytes = 0
        if not self.root.exists():
            return removed_bytes
        namespace_dirs = [
            path for path in self.root.iterdir()
            if path.is_dir() and (namespace is None or path.name == namespace)
        ]
        for namespace_dir in namespace_dirs:
            for attachment in namespace_dir.glob("*/*.artifacts"):
                entry = attachment.with_suffix(".json")
                if entry.exists():
                    continue
                removed_bytes += self._path_size(attachment)
                self._remove_path(attachment)
        return removed_bytes

    def _cleanup_unreferenced_blobs(self) -> int:
        """Remove CAS data unreachable from committed schema-2 build manifests."""
        if not self.blob_root.exists():
            return 0
        referenced = self._referenced_blob_digests()
        removed_bytes = 0
        for path in sorted(
            self.blob_root.rglob("*"),
            key=lambda candidate: len(candidate.parts),
            reverse=True,
        ):
            if path.is_dir() and not path.is_symlink():
                try:
                    path.rmdir()
                except OSError:
                    pass
                continue
            digest = path.name
            valid_location = (
                len(digest) == 64
                and all(char in "0123456789abcdef" for char in digest)
                and path.parent.name == digest[:2]
                and digest in referenced
                and path.is_file()
                and not path.is_symlink()
            )
            if valid_location:
                continue
            removed_bytes += self._path_size(path)
            self._remove_path(path)
        return removed_bytes

    def _referenced_blob_digests(self) -> set[str]:
        referenced: set[str] = set()
        for namespace, entry in self._entries():
            if namespace != "build":
                continue
            manifest_path = entry.with_name(f"{entry.stem}.artifacts") / "manifest"
            try:
                envelope = json.loads(entry.read_text(encoding="utf-8"))
                value = envelope.get("value")
                bundle = value.get("artifact_bundle") if isinstance(value, dict) else None
                if (
                    not isinstance(envelope, dict)
                    or envelope.get("schema") != CACHE_SCHEMA_VERSION
                    or envelope.get("key") != entry.stem
                    or not isinstance(bundle, dict)
                or bundle.get("schema") not in {1, 2, 3}
                    or bundle.get("key") != entry.stem
                ):
                    continue
                if manifest_path.stat().st_size > _MAX_ARTIFACT_MANIFEST_BYTES:
                    continue
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (
                FileNotFoundError,
                OSError,
                json.JSONDecodeError,
                AttributeError,
                TypeError,
            ):
                continue
            if (
                not isinstance(manifest, dict)
                or manifest.get("schema") not in {2, 3}
                or manifest.get("key") != entry.stem
                or not isinstance(manifest.get("entries"), list)
            ):
                continue
            for item in manifest["entries"]:
                if not isinstance(item, dict) or item.get("type") != "file":
                    continue
                digest = item.get("sha256")
                if (
                    isinstance(digest, str)
                    and len(digest) == 64
                    and all(char in "0123456789abcdef" for char in digest)
                ):
                    referenced.add(digest)
        return referenced
