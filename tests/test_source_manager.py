from __future__ import annotations

import tempfile
from pathlib import Path

from eleos.core.source_manager import SourceManager


def test_interrupted_branch_is_recovered_from_durable_journal() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        session = root / ".eleos" / "sessions" / "test-session"
        source = root / "main.cpp"
        source.write_text("old\n", encoding="utf-8")
        manager = SourceManager(root)
        manager.configure_transaction_journal(session)
        manager.begin_branch("crash")
        assert manager.apply_edit("main.cpp", "old", "new") == "OK"
        assert source.read_text(encoding="utf-8") == "new\n"

        recovered = SourceManager(root)
        recovered.configure_transaction_journal(session)
        assert recovered.recover_interrupted_transaction() == ["main.cpp"]
        assert source.read_text(encoding="utf-8") == "old\n"
        assert not (session / "active-transaction.json").exists()


def test_interrupted_branch_recovery_preserves_later_external_edit() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        session = root / ".eleos" / "sessions" / "test-session"
        source = root / "main.cpp"
        source.write_text("old\n", encoding="utf-8")
        manager = SourceManager(root)
        manager.configure_transaction_journal(session)
        manager.begin_branch("crash")
        manager.apply_edit("main.cpp", "old", "new")
        source.write_text("user edit\n", encoding="utf-8")

        recovered = SourceManager(root)
        recovered.configure_transaction_journal(session)
        try:
            recovered.recover_interrupted_transaction()
        except RuntimeError as error:
            assert "changed after Eleos wrote" in str(error)
        else:
            raise AssertionError("external edit should block automatic recovery")
        assert source.read_text(encoding="utf-8") == "user edit\n"


def test_branch_provenance_captures_diff_and_hashes_before_rollback() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "main.cpp"
        source.write_text("old\n", encoding="utf-8")
        manager = SourceManager(root)
        manager.begin_branch("hypothesis_7")
        assert manager.apply_edit("main.cpp", "old", "new") == "OK"

        provenance = manager.branch_provenance()

        assert provenance["label"] == "hypothesis_7"
        assert "-old" in provenance["unified_diff"]
        assert "+new" in provenance["unified_diff"]
        assert provenance["files"]["main.cpp"]["original_sha256"]
        assert provenance["files"]["main.cpp"]["branch_sha256"]
        assert (
            provenance["files"]["main.cpp"]["original_sha256"]
            != provenance["files"]["main.cpp"]["branch_sha256"]
        )

        manager.end_branch()
        assert source.read_text(encoding="utf-8") == "old\n"
        assert manager.branch_provenance() == {}


def test_search_bounds_a_huge_matching_line_around_the_match() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "embedded.svg").write_text(
            "a" * 600_000 + "needle-token" + "b" * 600_000,
            encoding="utf-8",
        )

        result = SourceManager(root).search("needle-token")

        assert len(result) < 500
        assert "needle-token" in result
        assert "a" * 1_000 not in result
        assert "b" * 1_000 not in result


def test_paged_read_preserves_whitespace_and_handles_utf16_log() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "trace.log").write_text("first\nmarker  \nend", encoding="utf-16")
        manager = SourceManager(root)
        assert manager.read_file("trace.log", offset=1, limit=1) == "2: marker  "
        assert "3 lines total" in manager.read_file("trace.log", offset=10, limit=1)
        assert "3 lines total" in manager.read_file("trace.log", offset=10**30, limit=1)


def test_search_enforces_one_total_character_budget() -> None:
    from eleos.core.source_manager import _MAX_SEARCH_CHARS

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for index in range(80):
            (root / f"match-{index:02d}.txt").write_text(
                f"prefix-{index} " + "x" * 300 + " target-value",
                encoding="utf-8",
            )

        result = SourceManager(root).search("target-value")

        assert len(result) <= _MAX_SEARCH_CHARS + 100
        assert "truncated by character budget" in result


def test_search_file_pattern_filters_candidates_during_enumeration() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "source.cpp").write_text("shared-token\n", encoding="utf-8")
        (root / "large.log").write_text("shared-token\n", encoding="utf-8")

        result = SourceManager(root).search(
            "shared-token", file_pattern="*.cpp"
        )

        assert "source.cpp" in result
        assert "large.log" not in result


def test_edit_file_batch_edits_apply_and_rollback_atomically() -> None:
    import asyncio
    from types import SimpleNamespace
    from eleos.core.conversation import ToolCall
    from eleos.core.tools import ToolExecutor
    from eleos.verifier.checker import Checker

    async def scenario() -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "app.cpp"
            target.write_text("int a = 1;\nint b = 2;\n", encoding="utf-8")
            manager = SourceManager(root)
            manager.begin_branch("batch")
            executor = ToolExecutor(manager, SimpleNamespace(), Checker())

            ok = await executor.execute(ToolCall(
                id="b1",
                name="edit_file",
                arguments={
                    "path": "app.cpp",
                    "edits": [
                        {"search": "int a = 1;", "replace": "int a = 10;"},
                        {"search": "int b = 2;", "replace": "int b = 20;"},
                    ],
                },
            ))
            assert ok == "OK"
            assert target.read_text(encoding="utf-8") == "int a = 10;\nint b = 20;\n"

            fail = await executor.execute(ToolCall(
                id="b2",
                name="edit_file",
                arguments={
                    "path": "app.cpp",
                    "edits": [
                        {"search": "int a = 10;", "replace": "int a = 100;"},
                        {"search": "int missing = 0;", "replace": "int missing = 1;"},
                    ],
                },
            ))
            assert fail.startswith("Error:")
            # Atomic rollback: first edit in failing batch must not persist.
            assert target.read_text(encoding="utf-8") == "int a = 10;\nint b = 20;\n"

    asyncio.run(scenario())
