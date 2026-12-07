"""Detect repeated observations within one experiment at completed tool-batch boundaries."""

import hashlib
import json
import re
from collections import Counter, OrderedDict, deque

_LINE_PREFIX_RE = re.compile(r"^(\d+):", re.MULTILINE)


def _observed_read_lines(args: dict, result: str) -> set[int]:
    """Return observed line numbers for a read_file call, or empty if unnumbered."""
    numbered = {int(match.group(1)) for match in _LINE_PREFIX_RE.finditer(result)}
    if numbered:
        return numbered
    offset = args.get("offset")
    limit = args.get("limit")
    if isinstance(offset, int) and isinstance(limit, int) and offset >= 0 and limit > 0:
        return set(range(offset, offset + min(limit, 2000)))
    return set()


class BranchProgress:
    window_size = 24
    repeat_threshold = 10

    def __init__(self):
        self.seen = OrderedDict()
        self.seen_lines: dict[str, set[int]] = {}
        self.window = deque(maxlen=self.window_size)
        self.warned = False

    def observe(self, name: str, args: dict, result: str) -> None:
        if name in {"edit_file", "create_file"} and result == "OK":
            self.reset()
            return
        if name in {"run_target", "run_diagnostic"}:
            self.reset()
            return
        scope = args.get("path", "")
        value = result
        if name == "run_shell":
            try:
                run = json.loads(result)
            except ValueError:
                run = None
            if isinstance(run, dict):
                # Timing and the per-call archive path change even for identical reads.
                value = [run.get(k) for k in ("exit_code", "timed_out", "stdout", "stderr")]
                scope = [args.get("command"), run.get("cwd")]
        elif name == "recall_tool_result":
            # Distinct queries or page offsets inspect different slices of archived output.
            scope = [args.get("query"), args.get("result_index"), args.get("offset")]
            try:
                page = json.loads(result)
            except ValueError:
                page = None
            if isinstance(page, dict) and "matches" in page:
                value = [[m.get(k) for k in ("tool", "arguments_preview", "result_preview")] for m in page["matches"]]
            elif isinstance(page, dict) and "text" in page:
                value = page["text"]
        key = hashlib.sha256(json.dumps([name, scope, value], ensure_ascii=False).encode("utf-8")).digest()
        repeated = key in self.seen
        self.seen[key] = None
        self.seen.move_to_end(key)
        if len(self.seen) > 2048:
            self.seen.popitem(last=False)
        if not repeated and name == "read_file":
            path = str(args.get("path") or "").strip()
            lines = _observed_read_lines(args, result) if path else set()
            if lines:
                prior = self.seen_lines.setdefault(path, set())
                if len(lines & prior) >= max(1, len(lines) // 2):
                    repeated = True
                prior.update(lines)
        self.window.append((name, repeated))

    def reset(self) -> None:
        self.seen.clear()
        self.seen_lines.clear()
        self.window.clear()
        self.warned = False

    def review(self) -> tuple[str, str] | None:
        if len(self.window) < self.window_size:
            return None
        repeats = Counter(name for name, repeated in self.window if repeated)
        if repeats.total() < self.repeat_threshold:
            # Allow a productive stretch after a warning to clear the escalation.
            if repeats.total() <= self.repeat_threshold // 2:
                self.warned = False
            return None
        action = "yield" if self.warned else "warn"
        self.warned = True
        self.window.clear()
        counts = ", ".join(f"{name} ×{n}" for name, n in repeats.most_common())
        return action, f"{repeats.total()} of {self.window_size} recent tool results repeated prior observations ({counts})."


class PlanningProgress:
    """Detect repeated read-only churning during strategy/planning turns.

    Unlike branch execution, planning has no edit or measurement tools and can
    spin indefinitely when context compaction evicts earlier file reads. This
    detector triggers an evidence-based nudge (never a hard cap or forced stop)
    when observations repeat or the same files are repeatedly re-read.
    """

    window_size = 12
    repeat_threshold = 4
    path_read_threshold = 5
    reread_batch_threshold = 6

    def __init__(self):
        self.seen = OrderedDict()
        self.window = deque(maxlen=self.window_size)
        self.path_reads: Counter[str] = Counter()
        self.recent_rereads = 0

    def observe(self, name: str, args: dict, result: str) -> None:
        scope = args.get("path", "")
        value = result
        if name == "recall_tool_result":
            scope = [args.get("query"), args.get("result_index"), args.get("offset")]
        key = hashlib.sha256(json.dumps([name, scope, value], ensure_ascii=False).encode("utf-8")).digest()
        repeated = key in self.seen
        self.seen[key] = None
        self.seen.move_to_end(key)
        if len(self.seen) > 2048:
            self.seen.popitem(last=False)
        self.window.append((name, repeated))
        if name == "read_file":
            path = str(args.get("path") or "").strip()
            if path:
                self.path_reads[path] += 1
                if self.path_reads[path] >= 3:
                    self.recent_rereads += 1

    def reset(self) -> None:
        self.seen.clear()
        self.window.clear()
        self.path_reads.clear()
        self.recent_rereads = 0

    def review(self) -> str | None:
        if len(self.window) >= self.window_size:
            repeats = Counter(name for name, repeated in self.window if repeated)
            if repeats.total() >= self.repeat_threshold:
                self.window.clear()
                self.recent_rereads = 0
                counts = ", ".join(f"{name} ×{n}" for name, n in repeats.most_common())
                return f"{repeats.total()} of {self.window_size} recent planning tool calls repeated prior observations ({counts})."
        hot_paths = [
            (path, count) for path, count in self.path_reads.most_common(3)
            if count >= self.path_read_threshold
        ]
        if hot_paths or self.recent_rereads >= self.reread_batch_threshold:
            top = hot_paths or self.path_reads.most_common(3)
            summary = ", ".join(f"{path} ×{count}" for path, count in top)
            self.window.clear()
            self.path_reads.clear()
            self.recent_rereads = 0
            return f"Planning has repeatedly re-read the same files ({summary})."
        return None
