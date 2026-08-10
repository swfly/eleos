from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from eleos.cache import (
    ArtifactBundleStore,
    ArtifactBundleError,
    PersistentCache,
    artifact_fingerprint,
    artifact_fingerprint_v2,
    artifact_snapshot_fingerprint,
)


class ArtifactBundleStoreTests(unittest.TestCase):
    def _store(self, root: Path) -> tuple[PersistentCache, ArtifactBundleStore, str]:
        cache = PersistentCache(root / ".eleos" / "cache")
        store = ArtifactBundleStore(root, cache)
        key = cache.make_key("build", {"input": "revision-one"})
        return cache, store, key

    def test_file_content_and_executable_mode_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached executable")
            artifact.chmod(0o755)
            cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["app"])
            assert fingerprint is not None

            self.assertTrue(store.capture(key, ["app"], fingerprint))
            cache.put("build", {"input": "revision-one"}, {"bundle": key})
            artifact.write_bytes(b"different output")
            artifact.chmod(0o600)

            self.assertTrue(store.restore(key, ["app"], fingerprint))
            self.assertEqual(artifact.read_bytes(), b"cached executable")
            if os.name != "nt":
                self.assertEqual(artifact.stat().st_mode & 0o777, 0o755)
            self.assertEqual(artifact_fingerprint(root, ["app"]), fingerprint)

    def test_directory_and_internal_relative_symlink_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            bundle.mkdir()
            (bundle / "data").write_bytes(b"payload")
            link = bundle / "current"
            try:
                link.symlink_to("data")
            except OSError as error:
                self.skipTest(f"symlinks unavailable: {error}")
            _cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["bundle"])
            assert fingerprint is not None

            self.assertTrue(store.capture(key, ["bundle"], fingerprint))
            link.unlink()
            (bundle / "data").write_bytes(b"changed")
            (bundle / "extra").write_bytes(b"extra")

            self.assertTrue(store.restore(key, ["bundle"], fingerprint))
            self.assertTrue(link.is_symlink())
            self.assertEqual(os.readlink(link), "data")
            self.assertEqual((bundle / "current").read_bytes(), b"payload")
            self.assertFalse((bundle / "extra").exists())

    def test_schema_three_capture_fingerprint_matches_manifest_and_restores(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            bundle.mkdir()
            (bundle / "data").write_bytes(b"snapshot")
            link = bundle / "current"
            try:
                link.symlink_to("data")
            except OSError as error:
                self.skipTest(f"symlinks unavailable: {error}")
            cache, store, key = self._store(root)
            expected = artifact_fingerprint_v2(root, ["bundle"])
            assert expected is not None

            captured = store.capture_current(key, ["bundle"])

            self.assertEqual(captured, expected)
            manifest = json.loads(
                (store._bundle_path(key) / "manifest").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["schema"], 3)
            self.assertEqual(manifest["artifact_fingerprint"], expected)
            self.assertEqual(
                artifact_snapshot_fingerprint(
                    manifest["declared"], manifest["entries"]
                ),
                expected,
            )
            (bundle / "data").write_bytes(b"changed")
            with patch(
                "eleos.cache.artifacts.artifact_fingerprint_v2",
                wraps=artifact_fingerprint_v2,
            ) as fingerprint_scan, patch.object(
                store,
                "_verify_blob",
                side_effect=AssertionError("schema-three restore reread CAS blob"),
            ):
                self.assertTrue(store.restore(key, ["bundle"], expected))
            self.assertEqual(fingerprint_scan.call_count, 1)
            self.assertEqual((bundle / "current").read_bytes(), b"snapshot")

    def test_schema_three_capture_rejects_output_change_after_stream(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"captured")
            _cache, store, key = self._store(root)
            original_copy = store._copy_blob
            changed = False

            def copy_then_change(path: Path):
                nonlocal changed
                result = original_copy(path)
                if not changed:
                    changed = True
                    artifact.write_bytes(b"changed")
                return result

            store._copy_blob = copy_then_change
            self.assertIsNone(store.capture_current(key, ["app"]))
            self.assertIn("changed during", store.last_error or "")
            self.assertFalse(store._bundle_path(key).exists())

    def test_schema_three_same_size_corrupt_blob_is_rejected_before_install(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached")
            cache, store, key = self._store(root)
            fingerprint = store.capture_current(key, ["app"])
            assert fingerprint is not None
            manifest = json.loads(
                (store._bundle_path(key) / "manifest").read_text(encoding="utf-8")
            )
            blob = cache.blob_path(manifest["entries"][0]["sha256"])
            blob.write_bytes(b"broken")
            self.assertEqual(blob.stat().st_size, len(b"cached"))
            artifact.write_bytes(b"current")

            self.assertFalse(store.restore(key, ["app"], fingerprint))
            self.assertTrue(store.last_restore_corrupt)
            self.assertIn("changed while staging", store.last_error or "")
            self.assertEqual(artifact.read_bytes(), b"current")

    def test_corrupt_blob_is_rejected_without_touching_current_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached")
            cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["app"])
            assert fingerprint is not None
            self.assertTrue(store.capture(key, ["app"], fingerprint))
            manifest = json.loads(
                (store._bundle_path(key) / "manifest").read_text(encoding="utf-8")
            )
            blob = cache.blob_path(manifest["entries"][0]["sha256"])
            blob.write_bytes(b"broken")
            artifact.write_bytes(b"current")

            self.assertFalse(store.restore(key, ["app"], fingerprint))
            self.assertTrue(store.last_restore_corrupt)
            self.assertEqual(artifact.read_bytes(), b"current")

    def test_manifest_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached")
            _cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["app"])
            assert fingerprint is not None
            self.assertTrue(store.capture(key, ["app"], fingerprint))
            manifest_path = store._bundle_path(key) / "manifest"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["entries"][0]["path"] = "../outside"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            artifact.write_bytes(b"current")

            self.assertFalse(store.restore(key, ["app"], fingerprint))
            self.assertTrue(store.last_restore_corrupt)
            self.assertEqual(artifact.read_bytes(), b"current")
            self.assertFalse((root.parent / "outside").exists())

    def test_install_failure_rolls_back_all_declared_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first"
            second = root / "second"
            first.write_bytes(b"cached-first")
            second.write_bytes(b"cached-second")
            _cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["first", "second"])
            assert fingerprint is not None
            self.assertTrue(
                store.capture(key, ["first", "second"], fingerprint)
            )
            first.write_bytes(b"current-first")
            second.write_bytes(b"current-second")

            real_replace = os.replace
            failed = False

            def fail_second_install(source, destination):
                nonlocal failed
                if Path(destination) == second and not failed:
                    failed = True
                    raise OSError("forced second install failure")
                return real_replace(source, destination)

            with patch("eleos.cache.artifacts.os.replace", side_effect=fail_second_install):
                self.assertFalse(
                    store.restore(key, ["first", "second"], fingerprint)
                )
            self.assertEqual(first.read_bytes(), b"current-first")
            self.assertEqual(second.read_bytes(), b"current-second")

    def test_process_death_restore_is_rolled_back_from_durable_journal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached")
            _cache, store, key = self._store(root)
            fingerprint = store.capture_current(key, ["app"])
            assert fingerprint is not None
            artifact.write_bytes(b"current")
            script = (
                "import os, sys\n"
                "from pathlib import Path\n"
                "import eleos.cache.artifacts as module\n"
                "from eleos.cache import ArtifactBundleStore, PersistentCache\n"
                "root = Path(sys.argv[1])\n"
                "store = ArtifactBundleStore(root, PersistentCache(root / '.eleos' / 'cache'))\n"
                "real_replace = os.replace\n"
                "def crash_after_install(source, destination):\n"
                "    real_replace(source, destination)\n"
                "    source_path = Path(source)\n"
                "    if Path(destination) == root / 'app' and 'stage' in source_path.parts:\n"
                "        os._exit(91)\n"
                "module.os.replace = crash_after_install\n"
                "store.restore(sys.argv[2], ['app'], sys.argv[3])\n"
            )
            process = subprocess.run(
                [sys.executable, "-c", script, str(root), key, fingerprint],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                check=False,
            )

            self.assertEqual(process.returncode, 91, process.stderr.decode())
            self.assertEqual(artifact.read_bytes(), b"cached")
            workspaces = list((root / ".eleos" / "artifact-restore").iterdir())
            self.assertEqual(len(workspaces), 1)
            self.assertTrue((workspaces[0] / "transaction.json").exists())
            self.assertTrue((workspaces[0] / "backup" / "0").exists())

            self.assertEqual(store.recover_incomplete_restores(["other"]), 0)
            self.assertEqual(artifact.read_bytes(), b"cached")
            self.assertEqual(store.recover_incomplete_restores(["app"]), 1)
            self.assertEqual(artifact.read_bytes(), b"current")
            self.assertEqual(
                list((root / ".eleos" / "artifact-restore").iterdir()), []
            )

    def test_process_death_after_backup_persistence_restores_original(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached")
            _cache, store, key = self._store(root)
            fingerprint = store.capture_current(key, ["app"])
            assert fingerprint is not None
            artifact.write_bytes(b"current")
            script = (
                "import os, sys\n"
                "from pathlib import Path\n"
                "from eleos.cache import ArtifactBundleStore, PersistentCache\n"
                "root = Path(sys.argv[1])\n"
                "store = ArtifactBundleStore(root, PersistentCache(root / '.eleos' / 'cache'))\n"
                "real_replace = store._durable_replace\n"
                "def crash_after_backup(source, destination):\n"
                "    real_replace(source, destination)\n"
                "    if Path(source) == root / 'app' and 'backup' in Path(destination).parts:\n"
                "        os._exit(90)\n"
                "store._durable_replace = crash_after_backup\n"
                "store.restore(sys.argv[2], ['app'], sys.argv[3])\n"
            )
            process = subprocess.run(
                [sys.executable, "-c", script, str(root), key, fingerprint],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                check=False,
            )

            self.assertEqual(process.returncode, 90, process.stderr.decode())
            self.assertFalse(artifact.exists())
            self.assertEqual(store.recover_incomplete_restores(["app"]), 1)
            self.assertEqual(artifact.read_bytes(), b"current")

    def test_durable_replace_syncs_both_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _cache, store, _key = self._store(root)
            source_dir = root / "source"
            destination_dir = root / "destination"
            source_dir.mkdir()
            destination_dir.mkdir()
            source = source_dir / "artifact"
            destination = destination_dir / "artifact"
            source.write_bytes(b"bytes")

            with patch.object(store, "_fsync_directory") as sync_directory:
                store._durable_replace(source, destination)

            self.assertEqual(destination.read_bytes(), b"bytes")
            self.assertEqual(
                [call.args[0] for call in sync_directory.call_args_list],
                [destination_dir, source_dir],
            )

    def test_restore_persists_recreated_artifact_parent_chain(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "dist" / "bin" / "app"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"cached")
            _cache, store, key = self._store(root)
            fingerprint = store.capture_current(key, ["dist/bin/app"])
            assert fingerprint is not None
            shutil.rmtree(root / "dist")

            with patch.object(
                store, "_fsync_directory", wraps=store._fsync_directory
            ) as sync_directory:
                self.assertTrue(
                    store.restore(key, ["dist/bin/app"], fingerprint)
                )

            synced = {call.args[0] for call in sync_directory.call_args_list}
            self.assertIn(root, synced)
            self.assertIn(root / "dist", synced)
            self.assertIn(root / "dist" / "bin", synced)
            self.assertEqual(artifact.read_bytes(), b"cached")

    def test_process_death_after_durable_commit_keeps_installed_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached")
            _cache, store, key = self._store(root)
            fingerprint = store.capture_current(key, ["app"])
            assert fingerprint is not None
            artifact.write_bytes(b"current")
            script = (
                "import os, sys\n"
                "from pathlib import Path\n"
                "from eleos.cache import ArtifactBundleStore, PersistentCache\n"
                "root = Path(sys.argv[1])\n"
                "store = ArtifactBundleStore(root, PersistentCache(root / '.eleos' / 'cache'))\n"
                "real_write = store._write_transaction_journal\n"
                "def crash_after_commit(path, journal):\n"
                "    real_write(path, journal)\n"
                "    if journal.get('state') == 'committed':\n"
                "        os._exit(92)\n"
                "store._write_transaction_journal = crash_after_commit\n"
                "store.restore(sys.argv[2], ['app'], sys.argv[3])\n"
            )
            process = subprocess.run(
                [sys.executable, "-c", script, str(root), key, fingerprint],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                check=False,
            )

            self.assertEqual(process.returncode, 92, process.stderr.decode())
            self.assertEqual(artifact.read_bytes(), b"cached")
            statuses = store.list_incomplete_restores()
            self.assertEqual(len(statuses), 1)
            self.assertEqual(statuses[0].state, "finalizable")
            self.assertEqual(statuses[0].backup_slots, ("0",))

            self.assertEqual(store.recover_incomplete_restores(["app"]), 1)
            self.assertEqual(artifact.read_bytes(), b"cached")
            self.assertEqual(
                list((root / ".eleos" / "artifact-restore").iterdir()), []
            )

    def test_process_death_during_recovery_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"installed")
            _cache, store, _key = self._store(root)
            workspace = root / ".eleos" / "artifact-restore" / "interrupted"
            backup = workspace / "backup" / "0"
            backup.parent.mkdir(parents=True)
            backup.write_bytes(b"original")
            (workspace / "transaction.json").write_text(json.dumps({
                "schema": 1,
                "entries": [{"path": "app", "backup": "0", "existed": True}],
            }), encoding="utf-8")
            script = (
                "import os, sys\n"
                "from pathlib import Path\n"
                "from eleos.cache import ArtifactBundleStore, PersistentCache\n"
                "root = Path(sys.argv[1])\n"
                "store = ArtifactBundleStore(root, PersistentCache(root / '.eleos' / 'cache'))\n"
                "real_replace = store._durable_replace\n"
                "def crash_after_replace(source, destination):\n"
                "    real_replace(source, destination)\n"
                "    os._exit(93)\n"
                "store._durable_replace = crash_after_replace\n"
                "store.recover_incomplete_restores(['app'])\n"
            )
            process = subprocess.run(
                [sys.executable, "-c", script, str(root)],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                check=False,
            )

            self.assertEqual(process.returncode, 93, process.stderr.decode())
            self.assertEqual(artifact.read_bytes(), b"original")
            self.assertFalse(backup.exists())
            self.assertTrue((workspace / "transaction.json").exists())

            self.assertEqual(store.recover_incomplete_restores(["app"]), 1)
            self.assertEqual(artifact.read_bytes(), b"original")
            self.assertFalse(workspace.exists())

    def test_committed_fingerprint_drift_preserves_backup_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"cached")
            _cache, store, key = self._store(root)
            fingerprint = store.capture_current(key, ["app"])
            assert fingerprint is not None
            artifact.write_bytes(b"current")

            with patch.object(store, "_remove_workspace_durable"):
                self.assertTrue(store.restore(key, ["app"], fingerprint))
            artifact.write_bytes(b"external-change")

            with self.assertRaisesRegex(
                ArtifactBundleError, "no longer match the journal"
            ):
                store.recover_incomplete_restores(["app"])
            status = store.list_incomplete_restores()
            self.assertEqual(status[0].state, "finalizable")
            workspace = root / ".eleos" / "artifact-restore" / status[0].workspace
            self.assertEqual(
                (workspace / "backup" / "0").read_bytes(), b"current"
            )
            self.assertEqual(artifact.read_bytes(), b"external-change")

    def test_unjournaled_backup_is_preserved_and_blocks_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _cache, store, _key = self._store(root)
            backup = root / ".eleos" / "artifact-restore" / "unknown" / "backup" / "0"
            backup.parent.mkdir(parents=True)
            backup.write_bytes(b"must survive")

            with self.assertRaisesRegex(
                ArtifactBundleError, "backup has no recovery journal"
            ):
                store.recover_incomplete_restores()
            self.assertEqual(backup.read_bytes(), b"must survive")

    def test_symlinked_backup_root_cannot_move_external_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            root.mkdir()
            (root / "app").write_bytes(b"installed")
            _cache, store, _key = self._store(root)
            workspace = root / ".eleos" / "artifact-restore" / "unsafe"
            workspace.mkdir(parents=True)
            (workspace / "transaction.json").write_text(json.dumps({
                "schema": 1,
                "entries": [{"path": "app", "backup": "0", "existed": True}],
            }), encoding="utf-8")
            external = Path(directory) / "external"
            external.mkdir()
            (external / "0").write_bytes(b"outside")
            try:
                (workspace / "backup").symlink_to(
                    external, target_is_directory=True
                )
            except OSError as error:
                self.skipTest(f"symlinks unavailable: {error}")

            with self.assertRaisesRegex(
                ArtifactBundleError, "backup path is not a real directory"
            ):
                store.recover_incomplete_restores()
            self.assertEqual((external / "0").read_bytes(), b"outside")
            self.assertEqual((root / "app").read_bytes(), b"installed")

    def test_symlink_to_nonartifact_is_not_materialized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source").write_bytes(b"source")
            link = root / "output"
            try:
                link.symlink_to("source")
            except OSError as error:
                self.skipTest(f"symlinks unavailable: {error}")
            _cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["output"])
            assert fingerprint is not None

            self.assertFalse(store.capture(key, ["output"], fingerprint))
            self.assertIn("outside declared artifacts", store.last_error or "")
            self.assertIsNone(artifact_fingerprint_v2(root, ["output"]))

    def test_global_cas_deduplicates_and_gc_preserves_shared_references(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "bundle"
            output.mkdir()
            (output / "shared").write_bytes(b"shared" * 1024)
            (output / "revision").write_bytes(b"first" * 1024)
            cache = PersistentCache(root / ".eleos" / "cache")
            store = ArtifactBundleStore(root, cache)
            first_material = {"input": "first"}
            first_key = cache.make_key("build", first_material)
            first_fingerprint = artifact_fingerprint(root, ["bundle"])
            assert first_fingerprint is not None
            self.assertTrue(
                store.capture(first_key, ["bundle"], first_fingerprint)
            )
            cache.put(
                "build",
                first_material,
                {"artifact_bundle": {"schema": 2, "key": first_key}},
            )

            (output / "revision").write_bytes(b"second" * 1024)
            second_material = {"input": "second"}
            second_key = cache.make_key("build", second_material)
            second_fingerprint = artifact_fingerprint(root, ["bundle"])
            assert second_fingerprint is not None
            self.assertTrue(
                store.capture(second_key, ["bundle"], second_fingerprint)
            )
            cache.put(
                "build",
                second_material,
                {"artifact_bundle": {"schema": 2, "key": second_key}},
            )

            def file_digests(key: str) -> dict[str, str]:
                manifest = json.loads(
                    (store._bundle_path(key) / "manifest").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(manifest["schema"], 2)
                return {
                    entry["path"]: entry["sha256"]
                    for entry in manifest["entries"]
                    if entry["type"] == "file"
                }

            first = file_digests(first_key)
            second = file_digests(second_key)
            shared_digest = first["bundle/shared"]
            self.assertEqual(shared_digest, second["bundle/shared"])
            self.assertNotEqual(
                first["bundle/revision"], second["bundle/revision"]
            )
            self.assertEqual(
                len([path for path in cache.blob_root.glob("*/*") if path.is_file()]),
                3,
            )
            self.assertFalse((store._bundle_path(first_key) / "blobs").exists())
            self.assertFalse((store._bundle_path(second_key) / "blobs").exists())
            physical_bytes = sum(
                path.stat().st_size
                for path in cache.root.rglob("*")
                if path.is_file() and not path.is_symlink()
            )
            self.assertEqual(cache.summary()["bytes"], physical_bytes)

            first_entry = cache._entry_path("build", first_key)
            old_time = time.time() - 60
            os.utime(first_entry, (old_time, old_time))
            result = cache.prune(max_age_s=30)

            self.assertEqual(result.removed_entries, 1)
            self.assertFalse(store._bundle_path(first_key).exists())
            self.assertTrue(store._bundle_path(second_key).exists())
            self.assertFalse(cache.blob_path(first["bundle/revision"]).exists())
            self.assertTrue(cache.blob_path(shared_digest).exists())
            self.assertTrue(cache.blob_path(second["bundle/revision"]).exists())
            (output / "shared").write_bytes(b"wrong")
            self.assertTrue(
                store.restore(second_key, ["bundle"], second_fingerprint)
            )
            self.assertEqual((output / "shared").read_bytes(), b"shared" * 1024)

            final = cache.prune(max_bytes=0)
            self.assertEqual(final.removed_entries, 1)
            self.assertEqual(final.remaining_bytes, 0)
            self.assertFalse(any(cache.blob_root.glob("*/*")))

    def test_uncommitted_capture_blobs_are_collected_by_maintenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app").write_bytes(b"uncommitted")
            cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["app"])
            assert fingerprint is not None
            self.assertTrue(store.capture(key, ["app"], fingerprint))
            self.assertTrue(any(cache.blob_root.glob("*/*")))

            result = cache.prune()

            self.assertEqual(result.removed_entries, 0)
            self.assertFalse(store._bundle_path(key).exists())
            self.assertFalse(any(cache.blob_root.glob("*/*")))
            self.assertGreater(result.removed_bytes, 0)

    def test_legacy_bundle_local_blobs_remain_restorable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"legacy")
            cache, store, key = self._store(root)
            fingerprint = artifact_fingerprint(root, ["app"])
            assert fingerprint is not None
            self.assertTrue(store.capture(key, ["app"], fingerprint))
            bundle = store._bundle_path(key)
            manifest_path = bundle / "manifest"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["schema"] = 1
            blobs = bundle / "blobs"
            blobs.mkdir()
            for entry in manifest["entries"]:
                if entry["type"] == "file":
                    shutil.copyfile(
                        cache.blob_path(entry["sha256"]), blobs / entry["sha256"]
                    )
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            shutil.rmtree(cache.root / "_cas")
            artifact.write_bytes(b"current")

            self.assertTrue(store.restore(key, ["app"], fingerprint))
            self.assertEqual(artifact.read_bytes(), b"legacy")


if __name__ == "__main__":
    unittest.main()
