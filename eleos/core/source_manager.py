"""File state management with snapshot/rollback for branch isolation.

SourceManager tracks project files, applies edits, and manages snapshots
so each optimization branch can be tested independently without affecting
other branches.
"""

from __future__ import annotations

import fnmatch
import difflib
import hashlib
import io
from itertools import islice
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from dataclasses import dataclass


_MAX_READ_CHARS = 40_000
_MAX_SEARCH_CHARS = 12_000
_MAX_SEARCH_LINE_CHARS = 320


@dataclass
class Snapshot:
    """A captured state of tracked files."""

    label: str
    files: dict[str, str]  # relative_path → content


@dataclass(frozen=True)
class BranchCheckpoint:
    """Exact candidate file state retained while a branch is suspended."""

    label: str
    files: dict[str, str | None]


class SourceManager:
    """Manages file reads, edits, and snapshot/rollback for branch isolation.

    Read operations may inspect any accessible path. Mutating operations remain
    restricted to the project root and participate in transactional rollback.
    """

    def __init__(
        self,
        project_dir: Path,
        modifiable_roots: tuple[str, ...] = (".",),
    ) -> None:
        self._project_dir = project_dir.resolve()
        self._modifiable_roots = tuple(
            (
                self._project_dir
                if path == "."
                else (self._project_dir / path).resolve(strict=False)
            )
            for path in modifiable_roots
        )
        self._snapshots: dict[str, Snapshot] = {}
        self._tracked_files: set[str] = set()  # relative paths of files we've touched
        self._discovery_generation = 0

        # Branch state
        self._in_branch: bool = False
        self._branch_label: str = ""
        self._branch_originals: dict[str, str | None] = {}  # path → original content (None = didn't exist)
        self._branch_edits: list[dict] = []  # ordered list of edits made
        self._branch_suspended: bool = False
        self._transaction_journal: Path | None = None
        self._journal_entries: dict[str, dict[str, str | None]] = {}

    def configure_transaction_journal(self, session_dir: Path) -> None:
        """Attach crash-recovery state to the owning durable session archive."""
        self._transaction_journal = session_dir / "active-transaction.json"

    @staticmethod
    def _content_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _write_transaction_journal(self) -> None:
        if self._transaction_journal is None:
            return
        payload = json.dumps({
            "schema": 1,
            "project_root": str(self._project_dir),
            "label": self._branch_label,
            "files": self._journal_entries,
        }, ensure_ascii=False, sort_keys=True)
        path = self._transaction_journal
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=".active-transaction-", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _journal_write(
        self, path: str, original: str | None, intended: str
    ) -> None:
        if not self._in_branch or self._transaction_journal is None:
            return
        entry = self._journal_entries.setdefault(path, {
            "original": original,
            "original_hash": (
                self._content_hash(original) if original is not None else None
            ),
            "expected_hash": None,
        })
        entry["expected_hash"] = self._content_hash(intended)
        self._write_transaction_journal()

    def _clear_transaction_journal(self) -> None:
        self._journal_entries = {}
        if self._transaction_journal is not None:
            try:
                self._transaction_journal.unlink()
            except FileNotFoundError:
                pass

    def recover_interrupted_transaction(self) -> list[str]:
        """Rollback a crashed branch without overwriting later external edits."""
        path = self._transaction_journal
        if path is None or not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Cannot read interrupted transaction journal: {error}") from error
        if (
            payload.get("schema") != 1
            or Path(str(payload.get("project_root", ""))).resolve()
            != self._project_dir
            or not isinstance(payload.get("files"), dict)
        ):
            raise RuntimeError("Interrupted transaction journal is invalid")
        restored: list[str] = []
        for relative, entry in payload["files"].items():
            if not isinstance(relative, str) or not isinstance(entry, dict):
                raise RuntimeError("Interrupted transaction journal has invalid entries")
            resolved = self._resolve(relative)
            original = entry.get("original")
            expected_hash = entry.get("expected_hash")
            current = (
                resolved.read_text(encoding="utf-8") if resolved.exists() else None
            )
            current_hash = self._content_hash(current) if current is not None else None
            original_hash = entry.get("original_hash")
            if current_hash not in {expected_hash, original_hash}:
                raise RuntimeError(
                    f"Cannot recover interrupted transaction because {relative} "
                    "changed after Eleos wrote it"
                )
            if original is None:
                if resolved.exists():
                    resolved.unlink()
            else:
                resolved.parent.mkdir(parents=True, exist_ok=True)
                resolved.write_text(str(original), encoding="utf-8")
            restored.append(relative)
        if restored:
            self._discovery_generation += 1
        self._clear_transaction_journal()
        return restored

    def checkpoint_file_hashes(self) -> dict[str, str]:
        """Fingerprint dynamically tracked source state at a safe boundary."""
        hashes: dict[str, str] = {}
        for relative in sorted(self._tracked_files):
            resolved = self._resolve(relative)
            if resolved.is_file():
                hashes[relative] = hashlib.sha256(resolved.read_bytes()).hexdigest()
        return hashes

    def restore_tracked_hashes(self, values: object) -> None:
        """Validate that confirmed source state did not drift while archived."""
        if not isinstance(values, dict) or not all(
            isinstance(path, str) and isinstance(digest, str)
            for path, digest in values.items()
        ):
            raise ValueError("Checkpoint tracked-file fingerprints are invalid")
        for relative, expected in values.items():
            resolved = self._resolve(relative)
            actual = (
                hashlib.sha256(resolved.read_bytes()).hexdigest()
                if resolved.is_file() else None
            )
            if actual != expected:
                raise RuntimeError(
                    f"Cannot resume because confirmed source file {relative} "
                    "changed after the checkpoint"
                )
        self._tracked_files.update(values)

    @property
    def project_dir(self) -> Path:
        return self._project_dir

    @property
    def discovery_generation(self) -> int:
        """Version read-only discovery state after harness-owned mutations."""
        return self._discovery_generation

    def _resolve(self, path: str) -> Path:
        """Resolve a relative path to absolute, ensuring it's within project."""
        resolved = (self._project_dir / path).resolve()
        try:
            resolved.relative_to(self._project_dir)
        except ValueError:
            raise ValueError(f"Path escapes project directory: {path}")
        if not any(
            resolved == allowed or self._is_relative_to(resolved, allowed)
            for allowed in self._modifiable_roots
        ):
            raise ValueError(f"Path is outside the contract modification boundary: {path}")
        return resolved

    @staticmethod
    def _is_relative_to(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _resolve_read(self, path: str) -> Path:
        """Resolve a read-only path without applying the write boundary."""
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self._project_dir / candidate
        return candidate.resolve()

    def _display_path(self, path: Path) -> str:
        try:
            shown = path.relative_to(self._project_dir)
        except ValueError:
            shown = path
        return str(shown).replace("\\", "/")

    def _discovery_path(self, path: Path, read_root: Path) -> Path:
        try:
            return path.relative_to(self._project_dir)
        except ValueError:
            try:
                return path.relative_to(read_root)
            except ValueError:
                return path

    def _inside_project(self, path: Path) -> bool:
        try:
            path.relative_to(self._project_dir)
            return True
        except ValueError:
            return False

    def _remember_original(self, path: str, content: str | None) -> None:
        snapshot = self._snapshots.setdefault(
            "original", Snapshot(label="original", files={})
        )
        snapshot.files.setdefault(path, content)  # type: ignore[arg-type]

    # --- Read Operations ---

    @staticmethod
    def _excluded_from_discovery(relative: Path) -> bool:
        """Hide internal state except generated build evidence needed by build mode."""
        parts = relative.parts
        if len(parts) >= 2 and parts[:2] == (".eleos", "build"):
            return False
        return any(part.startswith(".") for part in parts)

    def read_file(
        self,
        path: str,
        offset: int = 0,
        limit: int | None = None,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read file content, optionally limited by a standard offset/limit window.

        Args:
            path: Project-relative or absolute path.
            offset: Number of lines to skip (0-based).
            limit: Maximum number of lines to return. None = to end of file.
            start_line/end_line: Deprecated 1-based compatibility arguments.

        Returns:
            File content (with line numbers prefixed if range specified).
        """
        resolved = self._resolve_read(path)
        if not resolved.exists():
            return (
                f"Error: [file_not_found] File not found: {path}. "
                "Next action: use list_files or search to locate the file."
            )
        if resolved.is_dir():
            return (
                f"Error: [path_is_directory] {path} is a directory, not a file. "
                "Next action: use list_files for this path."
            )

        if start_line is not None or end_line is not None:
            offset = (start_line or 1) - 1
            if end_line is not None:
                limit = max(0, end_line - offset)

        try:
            with resolved.open("rb") as raw:
                bom = raw.read(2)
                raw.seek(0)
                encoding = "utf-16" if bom in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
                with io.TextIOWrapper(raw, encoding=encoding) as stream:
                    if offset or limit is not None:
                        skipped = sum(1 for _ in islice(stream, min(offset, sys.maxsize)))
                        numbered = []
                        chars = 0
                        stop = None if limit is None else min(limit, sys.maxsize)
                        for i, line in enumerate(islice(stream, stop), start=offset + 1):
                            text = line.removesuffix("\n")
                            row = f"{i}: {text}"
                            chars += len(row) + bool(numbered)
                            numbered.append(row)
                            if chars > _MAX_READ_CHARS:
                                return "\n".join(numbered)[:_MAX_READ_CHARS] + "\n... (truncated; narrow offset/limit or use search)"
                        if not numbered and skipped and limit != 0:
                            return f"(offset {offset} beyond end of file; {skipped} lines total)"
                        return "\n".join(numbered)
                    content = stream.read(_MAX_READ_CHARS + 1)
        except UnicodeDecodeError:
            return (
                f"Error: [binary_file] Cannot read {path} as text (binary file?). "
                "Next action: choose a text source file."
            )

        if len(content) > _MAX_READ_CHARS:
            return (
                content[:_MAX_READ_CHARS]
                + "\n... (truncated; use search, then read a relevant line range)"
            )
        return content

    def list_files(
        self,
        path: str = ".",
        pattern: str | None = None,
        recursive: bool = False,
    ) -> str:
        """List files in a directory.

        Args:
            path: Project-relative or absolute directory.
            pattern: Glob pattern to filter (e.g., '*.py').
            recursive: Return matching files below the directory, like rg --files.

        Returns:
            Newline-separated list of relative file paths.
        """
        resolved = self._resolve_read(path)
        if not resolved.exists():
            return f"Error: Directory not found: {path}"
        if not resolved.is_dir():
            return f"Error: {path} is a file, not a directory."

        entries: list[str] = []
        max_entries = 300
        try:
            candidates = resolved.rglob("*") if recursive else resolved.iterdir()
            for item in sorted(candidates):
                discovery_path = self._discovery_path(item, resolved)
                name = self._display_path(item)

                if (
                    self._inside_project(item)
                    and self._excluded_from_discovery(discovery_path)
                ):
                    continue

                # Recursive listings are a compact file map, not a directory tree.
                if recursive and not item.is_file():
                    continue

                if pattern and not fnmatch.fnmatch(item.name, pattern):
                    continue

                suffix = "/" if item.is_dir() else ""
                entries.append(f"{name}{suffix}")
                if len(entries) >= max_entries:
                    entries.append(
                        f"... (truncated at {max_entries} entries; narrow path or pattern)"
                    )
                    break
        except OSError as error:
            return f"Error: Cannot list {path}: {type(error).__name__}: {error}"

        if not entries:
            return "(empty directory)" if not pattern else f"(no files matching '{pattern}')"

        return "\n".join(entries)

    def search(
        self,
        pattern: str,
        path: str | None = None,
        regex: bool = False,
        file_pattern: str | None = None,
    ) -> str:
        """Search for text across project files.

        Args:
            pattern: Search string or regex.
            path: Limit search to a project-relative or absolute directory/file.
            regex: Whether to treat pattern as regex.
            file_pattern: Optional file-name glob used while enumerating directories.

        Returns:
            Matching lines formatted as "file:line_num: content".
        """
        search_root = self._resolve_read(path) if path else self._project_dir

        if not search_root.exists():
            return f"Error: Path not found: {path}"

        if regex:
            try:
                compiled = re.compile(pattern)
            except re.error as e:
                return (
                    f"Error: [invalid_regex] Invalid regex: {e}. "
                    "Next action: simplify the expression or resend the same text "
                    "with regex=false."
                )
        else:
            compiled = None

        if search_root.is_dir() and file_pattern:
            fast_result = self._search_with_ripgrep(
                search_root, pattern, file_pattern, compiled
            )
            if fast_result is not None:
                return fast_result

        results: list[str] = []
        result_chars = 0
        max_results = 50

        files_to_search: list[Path] = []
        if search_root.is_file():
            files_to_search = [search_root]
        else:
            candidate_pattern = file_pattern or "*"
            try:
                candidates = self._enumerate_search_candidates(
                    search_root, candidate_pattern
                )
                for f in candidates:
                    if not f.is_file():
                        continue
                    discovery_path = self._discovery_path(f, search_root)
                    if (
                        self._inside_project(f)
                        and self._excluded_from_discovery(discovery_path)
                    ):
                        continue
                    try:
                        if f.stat().st_size > 2 * 1024 * 1024:
                            continue
                    except OSError:
                        continue
                    files_to_search.append(f)
            except (OSError, ValueError) as error:
                return (
                    f"Error: Cannot search {path or '.'} with file pattern "
                    f"{candidate_pattern!r}: {type(error).__name__}: {error}"
                )

        for file_path in sorted(files_to_search):
            try:
                content = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                continue

            rel_path = self._display_path(file_path)

            for line_num, line in enumerate(content.splitlines(), 1):
                match_span: tuple[int, int] | None = None
                if compiled:
                    match = compiled.search(line)
                    if match is not None:
                        match_span = match.span()
                else:
                    start = line.find(pattern)
                    if start >= 0:
                        match_span = (start, start + len(pattern))

                if match_span is not None:
                    excerpt = self._search_line_excerpt(line, *match_span)
                    rendered = f"{rel_path}:{line_num}: {excerpt.rstrip()}"
                    separator_chars = 1 if results else 0
                    if result_chars + separator_chars + len(rendered) > _MAX_SEARCH_CHARS:
                        results.append(
                            "... (truncated by character budget; narrow path or pattern)"
                        )
                        return "\n".join(results)
                    results.append(rendered)
                    result_chars += separator_chars + len(rendered)
                    if len(results) >= max_results:
                        results.append(f"... (truncated at {max_results} results)")
                        return "\n".join(results)

        if not results:
            return f"No matches found for '{pattern}'"

        return "\n".join(results)

    def _search_with_ripgrep(
        self,
        search_root: Path,
        pattern: str,
        file_pattern: str,
        compiled: re.Pattern[str] | None,
    ) -> str | None:
        """Use ripgrep for filtered content search when it is available."""
        ripgrep = shutil.which("rg")
        if ripgrep is None:
            return None

        command = [
            ripgrep,
            "--no-config",
            "--hidden",
            "--no-ignore",
            "--no-messages",
            "--max-filesize",
            "2M",
            "--with-filename",
            "--line-number",
            "--column",
            "--null",
            "--glob",
            file_pattern,
        ]
        if compiled is None:
            command.append("--fixed-strings")
        command.extend(["--", pattern, str(search_root)])

        try:
            completed = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=20.0,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                "Error: Search exceeded 20 seconds. Narrow path or file_pattern "
                "before retrying."
            )
        except OSError:
            return None

        if completed.returncode not in {0, 1}:
            return None

        results: list[str] = []
        result_chars = 0
        for record in completed.stdout.splitlines():
            raw_path, separator, raw_match = record.partition(b"\0")
            if not separator:
                continue
            fields = raw_match.split(b":", 2)
            if len(fields) != 3:
                continue
            try:
                line_num = int(fields[0])
            except ValueError:
                continue

            file_path = Path(raw_path.decode("utf-8", errors="replace"))
            discovery_path = self._discovery_path(file_path, search_root)
            if (
                self._inside_project(file_path)
                and self._excluded_from_discovery(discovery_path)
            ):
                continue

            line = fields[2].decode("utf-8", errors="replace").rstrip("\r")
            if compiled is None:
                start = line.find(pattern)
                if start < 0:
                    continue
                match_span = (start, start + len(pattern))
            else:
                match = compiled.search(line)
                if match is None:
                    continue
                match_span = match.span()

            excerpt = self._search_line_excerpt(line, *match_span)
            rendered = (
                f"{self._display_path(file_path)}:{line_num}: {excerpt.rstrip()}"
            )
            separator_chars = 1 if results else 0
            if result_chars + separator_chars + len(rendered) > _MAX_SEARCH_CHARS:
                results.append(
                    "... (truncated by character budget; narrow path or pattern)"
                )
                return "\n".join(results)
            results.append(rendered)
            result_chars += separator_chars + len(rendered)
            if len(results) >= 50:
                results.append("... (truncated at 50 results)")
                return "\n".join(results)

        if not results:
            return f"No matches found for '{pattern}'"
        return "\n".join(results)

    @staticmethod
    def _enumerate_search_candidates(
        search_root: Path, file_pattern: str
    ) -> Iterable[Path]:
        """Enumerate filtered files quickly, with a dependency-free fallback."""
        ripgrep = shutil.which("rg")
        if ripgrep is None:
            return search_root.rglob(file_pattern)

        try:
            completed = subprocess.run(
                [
                    ripgrep,
                    "--files",
                    "--hidden",
                    "--no-ignore",
                    "--no-messages",
                    "--glob",
                    file_pattern,
                    str(search_root),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return search_root.rglob(file_pattern)

        if completed.returncode not in {0, 1}:
            return search_root.rglob(file_pattern)
        return [Path(line) for line in completed.stdout.splitlines() if line]

    @staticmethod
    def _search_line_excerpt(line: str, start: int, end: int) -> str:
        """Return a match-centered excerpt instead of an unbounded source line."""
        if len(line) <= _MAX_SEARCH_LINE_CHARS:
            return line
        match_center = start + max(0, end - start) // 2
        window_start = max(0, match_center - _MAX_SEARCH_LINE_CHARS // 2)
        window_end = min(len(line), window_start + _MAX_SEARCH_LINE_CHARS)
        window_start = max(0, window_end - _MAX_SEARCH_LINE_CHARS)
        excerpt = line[window_start:window_end]
        if window_start:
            excerpt = "..." + excerpt[3:]
        if window_end < len(line):
            excerpt = excerpt[:-3] + "..."
        return excerpt

    # --- Edit Operations ---

    def apply_edit(self, path: str, search: str, replace: str) -> str:
        """Apply a search/replace edit to a file.

        The search text must match exactly (including whitespace/indentation).
        On first edit of a file within a branch, the original content is backed up.

        Args:
            path: File to edit.
            search: Exact text to find.
            replace: Replacement text.

        Returns:
            "OK" on success, or error description.
        """
        if self._branch_suspended:
            return "Error: Cannot edit while the active branch is suspended for reference measurement"
        resolved = self._resolve(path)
        if not resolved.exists():
            return f"Error: File not found: {path}"

        search = search.replace("\r\n", "\n")
        replace = replace.replace("\r\n", "\n")
        if search == replace:
            return "Error: search and replace are identical — no change would be made. Review the file content and provide the actual text you want to change."

        try:
            content = resolved.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"Error: Cannot read {path} as text"

        # Track the file
        rel_path = str(resolved.relative_to(self._project_dir)).replace("\\", "/")

        # Find and replace
        if search not in content:
            # Try to give a helpful error
            search_stripped = search.strip()
            if search_stripped in content:
                return (
                    "Error: No exact match found. The text exists but whitespace/indentation "
                    "differs. Use read_file to see the exact content, then retry with correct whitespace."
                )
            return f"Error: No match found for the search text in {path}. Use read_file to see actual content."

        # Check for multiple matches
        count = content.count(search)
        if count > 1:
            return (
                f"Error: Found {count} matches in {path}. Provide more surrounding context "
                "in the search text to identify the correct location."
            )

        if self._in_branch and rel_path not in self._branch_originals:
            self._branch_originals[rel_path] = content
        self._tracked_files.add(rel_path)
        self._remember_original(rel_path, content)
        new_content = content.replace(search, replace, 1)
        self._journal_write(rel_path, content, new_content)
        resolved.write_text(new_content, encoding="utf-8")
        self._discovery_generation += 1

        # Record the edit for potential re-application
        if self._in_branch:
            self._branch_edits.append({"path": rel_path, "search": search, "replace": replace})

        return "OK"

    def create_file(self, path: str, content: str) -> str:
        """Create a new file.

        Args:
            path: File path relative to project root.
            content: File content.

        Returns:
            "OK" on success, or error description.
        """
        if self._branch_suspended:
            return "Error: Cannot create files while the active branch is suspended for reference measurement"
        resolved = self._resolve(path)
        if resolved.exists():
            return f"Error: File already exists: {path}. Use edit_file to modify it."

        # Ensure parent directory exists
        resolved.parent.mkdir(parents=True, exist_ok=True)

        rel_path = str(resolved.relative_to(self._project_dir)).replace("\\", "/")
        self._journal_write(rel_path, None, content)
        resolved.write_text(content, encoding="utf-8")
        self._discovery_generation += 1
        self._tracked_files.add(rel_path)
        self._remember_original(rel_path, None)

        # Mark as created during branch (no original to restore — just delete on rollback)
        if self._in_branch and rel_path not in self._branch_originals:
            self._branch_originals[rel_path] = None  # None means "file didn't exist"
            self._branch_edits.append({"path": rel_path, "create": content})

        return "OK"

    # --- Branch File Management ---

    def begin_branch(self, label: str) -> None:
        """Start a new branch. Edits from now on will be tracked and reversible.

        Files are backed up on first edit (lazy backup), not eagerly.
        """
        if self._in_branch:
            raise RuntimeError(f"Branch '{self._branch_label}' is already active")
        self._in_branch = True
        self._branch_label = label
        self._branch_originals: dict[str, str | None] = {}  # path → original content (None = didn't exist)
        self._branch_edits: list[dict] = []  # ordered list of edits made
        self._branch_suspended = False
        self._journal_entries = {}
        self._write_transaction_journal()

    def end_branch(self) -> None:
        """End the current branch, restoring all modified files to pre-branch state."""
        if not self._in_branch:
            return

        self._restore_branch_files(self._branch_originals)

        self._in_branch = False
        self._branch_label = ""
        self._branch_originals = {}
        self._branch_edits = []
        self._branch_suspended = False
        self._clear_transaction_journal()

    def branch_modified_files(self) -> list[str]:
        """Return sorted relative paths of uncommitted files in the active branch."""
        if not self._in_branch:
            return []
        return sorted(self._branch_originals.keys())

    def revert_branch_changes(self) -> list[str]:
        """Restore uncommitted branch edits to the last accepted checkpoint while staying in-branch."""
        if not self._in_branch:
            raise RuntimeError("No active branch to revert")
        if self._branch_suspended:
            raise RuntimeError("Cannot revert while the active branch is suspended")
        reverted = sorted(self._branch_originals.keys())
        if reverted:
            self._restore_branch_files(self._branch_originals)
            self._discovery_generation += 1
        self._branch_originals = {}
        self._branch_edits = []
        self._journal_entries = {}
        self._write_transaction_journal()
        return reverted

    def commit_branch(self) -> None:
        """Keep branch changes while discarding rollback bookkeeping."""
        if self._branch_suspended:
            raise RuntimeError("Cannot commit a branch while its reference state is active")
        self._in_branch = False
        self._branch_label = ""
        self._branch_originals = {}
        self._branch_edits = []
        self._branch_suspended = False
        self._clear_transaction_journal()

    def suspend_branch(self) -> BranchCheckpoint:
        """Temporarily restore branch originals while retaining candidate state."""
        if not self._in_branch:
            raise RuntimeError("No active branch to suspend")
        if self._branch_suspended:
            raise RuntimeError(f"Branch '{self._branch_label}' is already suspended")
        candidate_files = self._capture_branch_files()
        try:
            self._restore_branch_files(self._branch_originals)
        except BaseException:
            self._restore_branch_files(candidate_files)
            raise
        self._branch_suspended = True
        return BranchCheckpoint(self._branch_label, candidate_files)

    def resume_branch(self, checkpoint: BranchCheckpoint) -> None:
        """Restore an exact candidate checkpoint without changing its edit log."""
        if not self._in_branch or not self._branch_suspended:
            raise RuntimeError("No suspended branch to resume")
        if checkpoint.label != self._branch_label:
            raise ValueError(
                f"Checkpoint belongs to '{checkpoint.label}', not '{self._branch_label}'"
            )
        if set(checkpoint.files) != set(self._branch_originals):
            raise ValueError("Checkpoint file set does not match the active branch")
        reference_files = self._capture_branch_files()
        try:
            self._restore_branch_files(checkpoint.files)
        except BaseException:
            self._restore_branch_files(reference_files)
            raise
        self._branch_suspended = False

    def _capture_branch_files(self) -> dict[str, str | None]:
        files: dict[str, str | None] = {}
        for rel_path in self._branch_originals:
            resolved = self._resolve(rel_path)
            files[rel_path] = (
                resolved.read_text(encoding="utf-8") if resolved.exists() else None
            )
        return files

    def _restore_branch_files(self, files: dict[str, str | None]) -> None:
        changed = False
        for rel_path, content in files.items():
            resolved = self._resolve(rel_path)
            if content is None:
                if resolved.exists():
                    resolved.unlink()
                    changed = True
            else:
                resolved.parent.mkdir(parents=True, exist_ok=True)
                current = (
                    resolved.read_text(encoding="utf-8")
                    if resolved.is_file() else None
                )
                if current != content:
                    resolved.write_text(content, encoding="utf-8")
                    changed = True
        if changed:
            self._discovery_generation += 1

    def get_branch_edits(self) -> list[dict]:
        """Get the list of edits made during the current branch.

        Returns a list of dicts, each with:
        - {"path": str, "search": str, "replace": str} for edits
        - {"path": str, "create": str} for new files
        """
        return list(self._branch_edits)

    def branch_provenance(self) -> dict:
        """Describe the active transaction without retaining mutable source state."""
        if not self._in_branch:
            return {}
        files: dict[str, dict[str, str | bool | None]] = {}
        for relative, original in sorted(self._branch_originals.items()):
            resolved = self._resolve(relative)
            current = (
                resolved.read_text(encoding="utf-8") if resolved.is_file() else None
            )
            files[relative] = {
                "original_exists": original is not None,
                "original_sha256": (
                    self._content_hash(original) if original is not None else None
                ),
                "branch_exists": current is not None,
                "branch_sha256": (
                    self._content_hash(current) if current is not None else None
                ),
            }
        return {
            "schema": 1,
            "label": self._branch_label,
            "suspended": self._branch_suspended,
            "files": files,
            "edits": [dict(edit) for edit in self._branch_edits],
            "unified_diff": (
                "" if self._branch_suspended else self.get_branch_diff()
            ),
        }

    def has_branch_changes(self) -> bool:
        """Return whether the active branch has a net filesystem change."""
        return bool(self.get_branch_diff())

    @property
    def branch_active(self) -> bool:
        """Return whether writes are currently owned by a branch transaction."""
        return self._in_branch

    def get_branch_diff(self) -> str:
        """Return a complete unified diff for the active branch."""
        if not self._in_branch:
            return ""
        if self._branch_suspended:
            raise RuntimeError("Cannot diff a branch while its reference state is active")

        chunks: list[str] = []
        for rel_path, original in self._branch_originals.items():
            resolved = self._resolve(rel_path)
            current = resolved.read_text(encoding="utf-8") if resolved.exists() else ""
            before = [] if original is None else original.splitlines(keepends=True)
            after = current.splitlines(keepends=True)
            chunks.extend(difflib.unified_diff(
                before,
                after,
                fromfile="/dev/null" if original is None else f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            ))
        return "".join(chunks)

    def apply_edits(self, edits: list[dict]) -> list[str]:
        """Re-apply a list of edits (from a successful branch).

        Used during consolidation to combine successful branches.
        Returns a list of errors (empty = all succeeded).
        """
        affected: dict[str, str | None] = {}
        branch_originals = dict(self._branch_originals)
        branch_edits = list(self._branch_edits)
        tracked_files = set(self._tracked_files)

        for edit in edits:
            path = edit.get("path")
            if not isinstance(path, str):
                return ["candidate edit is missing a string path"]
            resolved = self._resolve(path)
            if path not in affected:
                affected[path] = (
                    resolved.read_text(encoding="utf-8") if resolved.exists() else None
                )

        errors: list[str] = []
        try:
            for edit in edits:
                path = edit["path"]
                if "create" in edit:
                    result = self.create_file(path, edit["create"])
                elif "search" in edit and "replace" in edit:
                    result = self.apply_edit(path, edit["search"], edit["replace"])
                else:
                    result = "Error: Candidate edit has no create or search/replace operation"
                if result != "OK":
                    errors.append(f"{path}: {result}")
                    break
        except (OSError, UnicodeError, ValueError) as error:
            errors.append(str(error))

        if errors:
            restored_any = False
            for path, content in affected.items():
                resolved = self._resolve(path)
                if content is None:
                    if resolved.exists():
                        resolved.unlink()
                        restored_any = True
                else:
                    resolved.parent.mkdir(parents=True, exist_ok=True)
                    current = (
                        resolved.read_text(encoding="utf-8")
                        if resolved.is_file() else None
                    )
                    if current != content:
                        resolved.write_text(content, encoding="utf-8")
                        restored_any = True
            self._branch_originals = branch_originals
            self._branch_edits = branch_edits
            self._tracked_files = tracked_files
            if restored_any:
                self._discovery_generation += 1
        return errors

    # --- Legacy Snapshot (kept for initial backup) ---

    def snapshot_files(self, label: str, paths: list[str]) -> None:
        """Snapshot specific files by path. Used for initial backup."""
        files: dict[str, str] = {}
        for path in paths:
            resolved = self._resolve(path)
            if resolved.exists():
                try:
                    files[path] = resolved.read_text(encoding="utf-8")
                    self._tracked_files.add(path)
                except UnicodeDecodeError:
                    pass
        self._snapshots[label] = Snapshot(label=label, files=files)

    def rollback_to(self, label: str) -> None:
        """Restore files to a named snapshot state."""
        if label not in self._snapshots:
            raise ValueError(f"No snapshot with label '{label}'")

        snap = self._snapshots[label]
        changed = False
        for rel_path, content in snap.files.items():
            resolved = self._resolve(rel_path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            current = (
                resolved.read_text(encoding="utf-8")
                if resolved.is_file() else None
            )
            if current != content:
                resolved.write_text(content, encoding="utf-8")
                changed = True
        if changed:
            self._discovery_generation += 1

    def get_snapshot(self, label: str) -> Snapshot | None:
        return self._snapshots.get(label)

    def resolve(self, path: str) -> Path:
        """Resolve a project path for collaborators that need filesystem access."""
        return self._resolve(path)

    def get_tracked_files(self) -> set[str]:
        """Return the set of tracked file paths."""
        return set(self._tracked_files)

    def track_file(self, path: str) -> None:
        """Explicitly add a file to tracking."""
        self._tracked_files.add(path)
