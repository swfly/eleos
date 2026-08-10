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


def test_search_enforces_one_total_character_budget() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for index in range(50):
            (root / f"match-{index:02d}.txt").write_text(
                f"prefix-{index} " + "x" * 300 + " target-value",
                encoding="utf-8",
            )

        result = SourceManager(root).search("target-value")

        assert len(result) <= 4_100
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
