"""Persistent content-addressed caches used by Eleos."""

from eleos.cache.locking import InterProcessFileLock, SynchronousFileLock
from eleos.cache.artifacts import (
    ArtifactBundleError,
    ArtifactBundleStore,
    RestoreTransactionStatus,
)
from eleos.cache.store import (
    artifact_fingerprint,
    artifact_fingerprint_v2,
    artifact_snapshot_fingerprint,
    CacheMaintenanceResult,
    CacheStats,
    PersistentCache,
    project_digest,
)

__all__ = [
    "artifact_fingerprint", "artifact_fingerprint_v2",
    "artifact_snapshot_fingerprint", "ArtifactBundleError", "ArtifactBundleStore",
    "CacheMaintenanceResult", "CacheStats",
    "InterProcessFileLock", "PersistentCache", "project_digest",
    "RestoreTransactionStatus", "SynchronousFileLock",
]
