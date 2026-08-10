from __future__ import annotations

import tempfile
import os
import time
import unittest
from pathlib import Path

from eleos.cache.store import artifact_fingerprint, PersistentCache, project_digest
from eleos.core.source_manager import SourceManager
from eleos.projects import (
    CommandSpec,
    ExecutionPlan,
    MeasurementPlan,
    ProjectInventory,
    ProjectRuntime,
)


class PersistentCacheTests(unittest.TestCase):
    def test_round_trip_and_stable_material_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            cache.put("unit", {"b": 2, "a": 1}, {"answer": 42})
            self.assertEqual(cache.get("unit", {"a": 1, "b": 2}), {"answer": 42})
            self.assertEqual(cache.stats.hits, 1)

    def test_corrupt_entry_is_a_miss(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            material = {"value": 1}
            cache.put("unit", material, {"ok": True})
            path = cache._entry_path("unit", cache.make_key("unit", material))
            path.write_text("not json", encoding="utf-8")
            self.assertIsNone(cache.get("unit", material))
            self.assertEqual(cache.stats.corruptions, 1)

    def test_validation_failure_counts_as_miss_not_hit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            material = {"value": 1}
            cache.put("unit", material, {"artifact": "old"})
            self.assertIsNone(cache.get(
                "unit", material,
                validator=lambda value: value.get("artifact") == "current",
            ))
            self.assertEqual(cache.stats.hits, 0)
            self.assertEqual(cache.stats.misses, 1)

    def test_peek_does_not_change_cache_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            material = {"value": 1}
            cache.put("unit", material, {"ok": True})
            writes = cache.stats.writes
            self.assertEqual(cache.peek("unit", material), {"ok": True})
            self.assertIsNone(cache.peek("unit", {"missing": True}))
            self.assertEqual(cache.stats.hits, 0)
            self.assertEqual(cache.stats.misses, 0)
            self.assertEqual(cache.stats.corruptions, 0)
            self.assertEqual(cache.stats.writes, writes)

    def test_attachment_path_rejects_untrusted_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            with self.assertRaisesRegex(ValueError, "Unsafe cache attachment key"):
                cache.attachment_path("build", "../../escape", "artifacts")

    def test_project_digest_tracks_content_not_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "main.py"
            source.write_text("print(1)\n", encoding="utf-8")
            first = project_digest(root, ["main.py"])
            source.touch()
            self.assertEqual(first, project_digest(root, ["main.py"]))
            source.write_text("print(2)\n", encoding="utf-8")
            self.assertNotEqual(first, project_digest(root, ["main.py"]))

    def test_project_wide_digest_excludes_all_eleos_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print(1)\n", encoding="utf-8")
            first = project_digest(root)
            state = root / ".eleos"
            state.mkdir()
            (state / "log.md").write_text("session state", encoding="utf-8")
            (state / "artifact-restore").mkdir()
            (state / "artifact-restore" / "temporary").write_bytes(b"bytes")
            self.assertEqual(first, project_digest(root))

    def test_artifact_fingerprint_tracks_file_content_and_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "app"
            artifact.write_bytes(b"first")
            first = artifact_fingerprint(root, ["app"])
            artifact.touch()
            self.assertEqual(first, artifact_fingerprint(root, ["app"]))
            artifact.write_bytes(b"second")
            second = artifact_fingerprint(root, ["app"])
            self.assertNotEqual(first, second)
            artifact.chmod(0o755)
            if os.name != "nt":
                self.assertNotEqual(second, artifact_fingerprint(root, ["app"]))

    def test_artifact_fingerprint_tracks_directory_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "bundle"
            output.mkdir()
            (output / "data.txt").write_text("one", encoding="utf-8")
            first = artifact_fingerprint(root, ["bundle"])
            (output / "data.txt").write_text("two", encoding="utf-8")
            self.assertNotEqual(first, artifact_fingerprint(root, ["bundle"]))

            (root / "one").write_text("same", encoding="utf-8")
            (root / "two").write_text("same", encoding="utf-8")
            link = root / "current"
            try:
                link.symlink_to("one")
            except OSError as error:
                self.skipTest(f"symlinks unavailable: {error}")
            link_first = artifact_fingerprint(root, ["current"])
            (root / "one").write_text("changed", encoding="utf-8")
            self.assertNotEqual(link_first, artifact_fingerprint(root, ["current"]))
            (root / "one").write_text("same", encoding="utf-8")
            link.unlink()
            link.symlink_to("two")
            self.assertNotEqual(link_first, artifact_fingerprint(root, ["current"]))

    def test_artifact_fingerprint_rejects_missing_escape_and_empty_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(artifact_fingerprint(root, []))
            self.assertIsNone(artifact_fingerprint(root, ["missing"]))
            self.assertIsNone(artifact_fingerprint(root, ["../outside"]))

    def test_runtime_digest_tracks_agent_created_dynamic_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print('ok')\n", encoding="utf-8")
            command = CommandSpec(("true",), label="noop")
            plan = ExecutionPlan(
                target="generic",
                run=command,
                measurement_plan=MeasurementPlan((command,)),
                source_files=("main.py",),
            )
            runtime = ProjectRuntime(ProjectInventory(root).describe(plan))
            original = runtime.input_digest
            runtime.add_dynamic_input("helper.py")
            self.assertEqual(original, runtime.input_digest)
            (root / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
            created = runtime.input_digest
            self.assertNotEqual(original, created)
            (root / "helper.py").write_text("VALUE = 2\n", encoding="utf-8")
            self.assertNotEqual(created, runtime.input_digest)

    def test_source_manager_rejects_sibling_prefix_escape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            root.mkdir()
            manager = SourceManager(root)
            with self.assertRaises(ValueError):
                manager.resolve("../project-other/file.py")

    def test_namespace_clear_preserves_other_entries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            cache.put("llm", {"key": 1}, {"value": 1})
            cache.put("profile", {"key": 2}, {"value": 2})
            result = cache.clear("llm")
            self.assertEqual(result.removed_entries, 1)
            self.assertIsNone(cache.get("llm", {"key": 1}))
            self.assertEqual(cache.get("profile", {"key": 2}), {"value": 2})

    def test_attachments_count_toward_size_and_follow_entry_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            material = {"key": "artifact"}
            key = cache.put("build", material, {"value": 1})
            assert key is not None
            attachment = cache.attachment_path("build", key, "artifacts")
            attachment.mkdir()
            (attachment / "blob").write_bytes(b"x" * 4096)

            summary = cache.summary()
            self.assertGreaterEqual(summary["namespaces"]["build"]["bytes"], 4096)
            result = cache.clear("build")
            self.assertEqual(result.removed_entries, 1)
            self.assertGreaterEqual(result.removed_bytes, 4096)
            self.assertFalse(attachment.exists())

    def test_prune_removes_orphan_attachments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            key = cache.make_key("build", {"orphan": True})
            attachment = cache.attachment_path("build", key, "artifacts")
            attachment.mkdir(parents=True)
            (attachment / "blob").write_bytes(b"orphan")

            result = cache.prune()
            self.assertGreaterEqual(result.removed_bytes, len(b"orphan"))
            self.assertFalse(attachment.exists())

    def test_prune_removes_expired_then_oldest_to_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = PersistentCache(Path(directory))
            old_key = {"key": "old"}
            cache.put("profile", old_key, {"payload": "x" * 100})
            old_path = cache._entry_path("profile", cache.make_key("profile", old_key))
            old_time = time.time() - 10 * 86400
            os.utime(old_path, (old_time, old_time))
            cache.put("profile", {"key": "new"}, {"payload": "y" * 100})

            result = cache.prune(max_age_s=5 * 86400)
            self.assertEqual(result.removed_entries, 1)
            self.assertIsNone(cache.get("profile", old_key))
            self.assertEqual(cache.summary()["entries"], 1)

            result = cache.prune(max_bytes=0)
            self.assertEqual(result.removed_entries, 1)
            self.assertEqual(result.remaining_entries, 0)


if __name__ == "__main__":
    unittest.main()
