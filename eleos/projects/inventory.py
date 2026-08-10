"""Generic repository inventory with no project or build-system inference."""

from __future__ import annotations

import os
import subprocess
from collections import deque
from pathlib import Path

from eleos.projects.models import DiscoveryReport, ExecutionPlan


_IGNORED_DIRS = {".git", ".eleos"}
_INITIAL_PATH_LIMIT = 400
_INITIAL_CHARACTER_BUDGET = 32_000
_MAX_ENTRIES_PER_DIRECTORY = 1_000
_MAX_SCANNED_DIRECTORIES = 2_000
_MAX_SCANNED_ENTRIES = 20_000


class ProjectInventory:
    """Expose files as evidence; never select commands or optimization strategy."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root.resolve()

    def paths(self, limit: int = 5000) -> tuple[str, ...]:
        """Return a bounded breadth-first map without walking the whole tree."""
        result: list[str] = []
        directories: deque[Path] = deque((self.root,))
        scanned_directories = 0
        scanned_entries = 0
        scan_limit = min(
            _MAX_SCANNED_ENTRIES,
            max(_MAX_ENTRIES_PER_DIRECTORY * 2, limit * 10),
        )

        while (
            directories
            and scanned_directories < _MAX_SCANNED_DIRECTORIES
            and scanned_entries < scan_limit
        ):
            directory = directories.popleft()
            scanned_directories += 1
            try:
                iterator = os.scandir(directory)
            except OSError:
                continue
            entries = []
            try:
                with iterator:
                    for entry in iterator:
                        scanned_entries += 1
                        if entry.name in _IGNORED_DIRS:
                            continue
                        entries.append(entry)
                        if (
                            len(entries) >= _MAX_ENTRIES_PER_DIRECTORY
                            or scanned_entries >= scan_limit
                        ):
                            break
            except OSError:
                continue

            for entry in sorted(entries, key=lambda item: item.name):
                path = Path(entry.path)
                try:
                    if entry.is_dir(follow_symlinks=False):
                        directories.append(path)
                    elif entry.is_file(follow_symlinks=False) or entry.is_symlink():
                        relative = path.relative_to(self.root)
                        result.append(str(relative).replace("\\", "/"))
                except (OSError, ValueError):
                    continue

        # Breadth-first ordering keeps root manifests and shallow source files
        # visible even when an early alphabetic directory contains many artifacts.
        result.sort(key=lambda item: (item.count("/"), item))
        return tuple(result[:limit])

    def inventory(self) -> str:
        paths = self.paths(limit=_INITIAL_PATH_LIMIT + 1)
        lines = [
            "Bounded initial repository map (shallow paths first):",
            "Top-level entries:",
        ]
        try:
            top_level = sorted(self.root.iterdir(), key=lambda path: path.name)
        except OSError:
            top_level = []
        for path in top_level:
            if path.name in _IGNORED_DIRS:
                continue
            suffix = "/" if path.is_dir() else ""
            lines.append(f"  {path.name}{suffix}")

        lines.append("Representative files:")
        shown = 0
        for item in paths:
            if shown >= _INITIAL_PATH_LIMIT:
                break
            path = self.root / item
            try:
                size = path.stat().st_size
            except OSError:
                size = -1
            line = f"  {item} ({size} bytes)"
            current_size = sum(len(existing) + 1 for existing in lines)
            if current_size + len(line) > _INITIAL_CHARACTER_BUDGET:
                break
            lines.append(line)
            shown += 1
        if len(paths) > shown:
            lines.append(
                "  ... initial map truncated by its context budget; use "
                "list_files/search/read_file to explore relevant paths"
            )
        repository = self.repository_info()
        lines.append(f"Repository: {repository}")
        lines.append(
            "No commands or project type were inferred. Inspect relevant files and "
            "construct the session contract explicitly."
        )
        return "\n".join(lines)

    def describe(self, plan: ExecutionPlan) -> DiscoveryReport:
        return DiscoveryReport(
            project_root=self.root,
            plan=plan,
            inventory=self.paths(),
            repository=self.repository_info(),
        )

    def repository_info(self) -> dict[str, str]:
        def git(*args: str) -> str:
            try:
                result = subprocess.run(
                    ["git", *args],
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                return ""
            return result.stdout.strip() if result.returncode == 0 else ""

        return {
            "revision": git("rev-parse", "HEAD") or "unknown",
            "branch": git("branch", "--show-current") or "unknown",
            "status": git("status", "--short", "--untracked-files=no") or "clean/unknown",
        }
