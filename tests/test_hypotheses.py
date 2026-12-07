from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from eleos.core.conversation import ToolCall
from eleos.core.hypotheses import (
    HypothesisLibrary,
    HypothesisRecord,
    blocker_fingerprint,
    normalize_blocker_reason,
    compact_attempt_summary,
    direction_fingerprint,
    direction_scope,
)
from eleos.core.source_manager import SourceManager
from eleos.core.tools import ToolExecutor, get_tools_for_state
from eleos.verifier.checker import Checker


def _record() -> HypothesisRecord:
    return HypothesisRecord(
        hypothesis_id="session-h0001",
        session_id="session",
        sequence=1,
        target="tests",
        optimization_mode="build",
        objective="1.15x",
        direction="Batch CUDA translation units with a unity build",
        baseline_time_s=100.0,
        best_time_s=100.0,
    )


class HypothesisLibraryTests(unittest.TestCase):
    def test_archive_log_references_and_legacy_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            library = HypothesisLibrary(root)
            record = _record()
            record_path = library.save(record)
            payload = record.as_dict()
            for field in ("diagnostics", "next_action", "work"):
                del payload[field]
            payload["schema_version"] = 4
            record_path.write_text(json.dumps(payload), encoding="utf-8")
            legacy = library.get(record.hypothesis_id)
            self.assertEqual(legacy.diagnostics, [])
            self.assertEqual(legacy.work, {})
            self.assertEqual(library.artifacts(legacy)["archive"]["status"], "missing")

            archive = root / ".eleos" / "sessions" / record.session_id
            archive.mkdir(parents=True)
            log = archive / "present.log"
            log.write_text("actual runtime evidence", encoding="utf-8")
            paths = [file.relative_to(root).as_posix() for file in (log, archive / "missing.log")]
            record = replace(legacy, work={"execution_logs": paths})
            logs = library.artifacts(record)["logs"]
            self.assertEqual([item["status"] for item in logs], ["available", "missing"])
            self.assertEqual(SourceManager(root).read_file(logs[0]["path"]), "actual runtime evidence")

    def test_blocker_identity_ignores_volatile_numbers(self) -> None:
        first = "CSV producer missing after probe exit 1"
        second = "CSV producer missing after probe exit 2"

        self.assertEqual(blocker_fingerprint(first), blocker_fingerprint(second))
        self.assertIn("<number>", normalize_blocker_reason(first))

    def test_persists_and_searches_measured_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            library = HypothesisLibrary(Path(directory))
            path = library.save(_record())
            initial = json.loads(path.read_text(encoding="utf-8"))
            created_at = initial["created_at"]
            self.assertEqual(initial["status"], "proposed")
            library.save(replace(
                _record(),
                status="falsified",
                candidate_time_s=110.0,
                description="build failed with duplicate symbols",
                summary="Tried CUDA unity; duplicate symbols falsified the direction.",
            ))

            found = library.search("CUDA duplicate", status="falsified")

            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].hypothesis_id, "session-h0001")
            self.assertEqual(found[0].candidate_time_s, 110.0)
            self.assertIn("CUDA unity", found[0].summary)
            self.assertEqual(found[0].created_at, created_at)

    def test_rejects_unsafe_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            library = HypothesisLibrary(Path(directory))
            with self.assertRaises(ValueError):
                library.save(replace(_record(), hypothesis_id="../outside"))

    def test_session_ledger_exposes_compact_scope_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            library = HypothesisLibrary(Path(directory))
            direction = (
                "src/kernel.cpp ray traversal - Evidence: profiler hotspot - "
                "Mechanism: reduce redundant traversal"
            )
            library.save(replace(
                _record(),
                direction=direction,
                scope=direction_scope(direction),
                direction_fingerprint=direction_fingerprint(direction),
                status="falsified",
                description="no measurable improvement",
            ))

            ledger = library.session_ledger("session")

            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0]["scope"], "src/kernel.cpp ray traversal")
            self.assertEqual(
                ledger[0]["fingerprint"], direction_fingerprint(direction)
            )
            self.assertEqual(ledger[0]["status"], "falsified")
            self.assertIn("no measurable improvement", ledger[0]["summary"])

    def test_session_ledger_can_return_every_attempt_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            library = HypothesisLibrary(Path(directory))
            for sequence in range(1, 22):
                library.save(replace(
                    _record(),
                    hypothesis_id=f"session-h{sequence:04d}",
                    sequence=sequence,
                    status="falsified",
                    description=f"result {sequence}",
                    summary=f"attempt summary {sequence}",
                ))

            recent = library.session_ledger("session", limit=16)
            complete = library.session_ledger("session", limit=None)

            self.assertEqual(len(recent), 16)
            self.assertEqual(len(complete), 21)
            self.assertEqual(complete[0]["summary"], "attempt summary 1")
            self.assertEqual(complete[-1]["summary"], "attempt summary 21")

    def test_session_records_filters_blocked_hypotheses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            library = HypothesisLibrary(Path(directory))
            library.save(replace(_record(), status="blocked", blocked_reason="missing CSV"))
            library.save(replace(
                _record(),
                hypothesis_id="session-h0002",
                sequence=2,
                status="diagnosed",
            ))

            blocked = library.session_records("session", status="blocked")

            self.assertEqual([record.hypothesis_id for record in blocked], ["session-h0001"])

    def test_fallback_attempt_summary_is_bounded_and_carries_both_sides(self) -> None:
        summary = compact_attempt_summary(
            "Batch expensive translation units - Evidence: compiler trace",
            "The build exposed duplicate symbols and the direction was rejected. " * 8,
        )

        self.assertLessEqual(len(summary), 180)
        self.assertIn("Batch expensive translation units", summary)
        self.assertIn("duplicate symbols", summary)

    def test_persists_and_searches_diagnostic_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            library = HypothesisLibrary(Path(directory))
            library.save(replace(
                _record(),
                status="diagnosed",
                description="instrumentation localized the dominant stage",
            ))

            found = library.search("dominant stage", status="diagnosed")
            ledger = library.session_ledger("session")

            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].status, "diagnosed")
            self.assertEqual(ledger[0]["status"], "diagnosed")


class HypothesisToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_strategize_can_search_and_inspect_library(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = HypothesisLibrary(root)
            library.save(replace(
                _record(),
                status="falsified",
                description="no measurable improvement",
                summary="The complete workload showed no measurable improvement.",
            ))
            executor = ToolExecutor(
                SourceManager(root),
                SimpleNamespace(),
                Checker(),
                hypothesis_library=library,
            )

            tool_names = {
                tool["function"]["name"]
                for tool in get_tools_for_state("strategize")
            }
            self.assertIn("search_hypotheses", tool_names)
            self.assertIn("inspect_hypothesis", tool_names)
            search_tool = next(
                tool for tool in get_tools_for_state("strategize")
                if tool["function"]["name"] == "search_hypotheses"
            )
            self.assertIn(
                "diagnosed",
                search_tool["function"]["parameters"]["properties"]["status"]["enum"],
            )

            search_result = await executor.execute(ToolCall(
                id="search-history",
                name="search_hypotheses",
                arguments={"query": "unity", "status": "falsified"},
            ))
            hit, = json.loads(search_result)
            self.assertEqual(hit["hypothesis_id"], "session-h0001")
            self.assertIn("no measurable improvement", hit["summary"])
            self.assertNotIn("direction", hit)

            inspect_result = await executor.execute(ToolCall(
                id="inspect-history",
                name="inspect_hypothesis",
                arguments={"hypothesis_id": "session-h0001"},
            ))
            detail = json.loads(inspect_result)
            self.assertEqual(detail["status"], "falsified")
            self.assertEqual(detail["direction"], _record().direction)

    async def test_numbered_lookup_and_read_only_archived_edit_pages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from eleos.core.session_artifacts import SessionArtifacts
            archive = SessionArtifacts(root, {})
            library = HypothesisLibrary(root)
            library.save(replace(_record(), session_id=archive.session_id,
                                 hypothesis_id=archive.session_id + "-h0001"))
            archive.append_jsonl("branch-provenance.jsonl", {
                "hypothesis_sequence": 1, "outcome": "diagnosed",
                "edits": [{"path": "probe", "create": "a" * 2000 + "marker"}],
            })
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker(), library, archive)
            args = {"hypothesis_id": "#1", "view": "edits"}
            async def inspect(**extra):
                return json.loads(await executor.execute(ToolCall("history", "inspect_hypothesis", {**args, **extra})))
            self.assertEqual((await inspect())["file_edit_indices"], {"probe": [0]})
            self.assertEqual((await inspect(edit_index=0))["next_offset"], 2000)
            self.assertEqual((await inspect(edit_index=0, offset=2000))["edit"]["create"], "marker")
            self.assertFalse((root / "probe").exists())

    async def test_search_hypotheses_defaults_to_current_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from eleos.core.session_artifacts import SessionArtifacts
            archive = SessionArtifacts(root, {})
            library = HypothesisLibrary(root)
            library.save(replace(
                _record(),
                session_id="older-session",
                hypothesis_id="older-session-h0001",
                direction="old workload legacy idea",
            ))
            library.save(replace(
                _record(),
                session_id=archive.session_id,
                hypothesis_id=archive.session_id + "-h0001",
                direction="current session idea",
            ))
            executor = ToolExecutor(SourceManager(root), SimpleNamespace(), Checker(), library, archive)
            default_hits = json.loads(await executor.execute(ToolCall(
                id="cur", name="search_hypotheses", arguments={"query": "idea"},
            )))
            self.assertEqual([h["session_id"] for h in default_hits], [archive.session_id])
            all_hits = json.loads(await executor.execute(ToolCall(
                id="all", name="search_hypotheses", arguments={"query": "idea", "include_other_sessions": True},
            )))
            self.assertEqual({h["session_id"] for h in all_hits}, {"older-session", archive.session_id})


if __name__ == "__main__":
    unittest.main()
