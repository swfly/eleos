"""Persistent exploration directions, method sessions, and controlled experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _text(row: dict, key: str, limit: int = 1200) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{key} must contain 1 to {limit} characters")
    return value.strip()


@dataclass
class MapEntry:
    path: str
    symbol: str
    role: str
    flow: str
    digest: str


@dataclass
class Experiment:
    sequence: int
    variant: str
    control: str
    check: str
    kind: str
    baseline_version: int
    status: str = "running"
    outcome: str = ""
    time_s: float | None = None
    integration: str = ""
    reason: str = ""
    stalled: bool = False

    @property
    def instruction(self) -> str:
        return f"Kind: {self.kind} | {self.variant} | Control: {self.control} | Check: {self.check}"


@dataclass
class MethodSession:
    id: str
    title: str
    experiments: list[Experiment] = field(default_factory=list)
    status: str = "open"
    conclusion: str = ""
    evidence: list[int] = field(default_factory=list)
    remaining_variants: list[str] = field(default_factory=list)
    ruled_out: list[dict] = field(default_factory=list)


@dataclass
class Direction:
    id: str
    title: str
    question: str
    sessions: list[MethodSession] = field(default_factory=list)
    status: str = "open"
    conclusion: str = ""
    evidence: list[int] = field(default_factory=list)
    prediction: str = ""
    findings: dict[int, str] = field(default_factory=dict)

    @property
    def method(self) -> MethodSession | None:
        return next((s for s in self.sessions if s.status == "open"), None)


@dataclass
class Exploration:
    directions: list[Direction] = field(default_factory=list)
    code_map: list[MapEntry] = field(default_factory=list)
    legacy_through: int = 0
    revision: int = 0
    overview: str = ""

    def __post_init__(self) -> None:
        # Process-local fast path. Resume rechecks content against the persisted SHA.
        self._file_cache: dict[Path, tuple[tuple[int, int, int], str]] = {}
        self.map_dirty = bool(self.code_map)

    @property
    def current(self) -> Direction | None:
        return next((d for d in self.directions if d.status == "open"), None)

    @property
    def current_experiment(self) -> Experiment | None:
        direction = self.current
        method = direction.method if direction else None
        return method.experiments[-1] if method and method.experiments else None

    @property
    def finished(self) -> bool:
        return bool(self.directions) and all(d.status != "open" for d in self.directions)

    def snapshot(self) -> dict:
        current = self.current
        return {"schema": 3, "active_direction_id": current.id if current else None, **asdict(self)}

    @classmethod
    def restore(cls, data: dict) -> Exploration:
        if data.get("schema") not in {1, 2, 3}:
            raise ValueError("Unsupported exploration checkpoint")
        directions = []
        for item in data["directions"]:
            sessions = []
            for method in item["sessions"]:
                sessions.append(MethodSession(**{**method, "experiments": [
                    Experiment(**trial) for trial in method["experiments"]
                ]}))
            findings = {int(n): text for n, text in item.get("findings", {}).items()}
            direction = Direction(**{**item, "sessions": sessions, "findings": findings})
            if (data["schema"] < 3 and direction.status in {"resolved", "blocked"}
                    and not any(m.experiments for m in sessions)):
                for n in direction.evidence:
                    direction.findings.setdefault(n, direction.conclusion)
                direction.status, direction.conclusion, direction.evidence = "open", "", []
            directions.append(direction)
        return cls(directions, [MapEntry(**v) for v in data["code_map"]],
                   data["legacy_through"], data["revision"], data.get("overview", ""))

    def _digest(self, root: Path, path: str) -> str:
        file = (root / path).resolve()
        if not file.is_file():
            raise ValueError(f"Code map anchor is not an existing readable file: {path}")
        info = file.stat()
        stamp = (info.st_mtime_ns, info.st_ctime_ns, info.st_size)
        cached = self._file_cache.get(file)
        if cached and cached[0] == stamp:
            return cached[1]
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(131072), b""):
                digest.update(chunk)
        value = digest.hexdigest()
        self._file_cache[file] = (stamp, value)
        return value

    def map_context(self, root: Path) -> str:
        rows = []
        digests = {}
        for entry in self.code_map:
            if entry.path not in digests:
                try:
                    digests[entry.path] = self._digest(root, entry.path)
                except (OSError, ValueError):
                    digests[entry.path] = None
            ext = " [external reference]" if Path(entry.path).is_absolute() else ""
            state = " [changed; verify before relying on this entry]" if digests[entry.path] != entry.digest else ""
            rows.append(f"- {entry.path} · {entry.symbol}{ext}{state}: {entry.role}. {entry.flow}")
        return "\n".join([self.overview, *rows]).strip()

    def context(self) -> str:
        lines = []
        direction = self.current
        if direction:
            lines.append(f"Required direction {direction.id} of {len(self.directions)}: {direction.title}. {direction.question}")
            if direction.prediction:
                lines.append(f"  Prediction: {direction.prediction}")
            for n, finding in list(direction.findings.items())[-3:]:
                lines.append(f"  #{n}: {finding}")
            for session in direction.sessions:
                lines.append(f"  {session.id} [{session.status}] {session.title}: {session.conclusion}")
                if session is direction.method:
                    lines.append(self.method_context())
        return "\n".join(lines)

    def method_context(self) -> str:
        method = self.current.method if self.current else None
        if not method:
            return ""
        trials = method.experiments
        lines = []
        if method.remaining_variants:
            lines.append("Still to examine: " + ", ".join(method.remaining_variants))
        if len(trials) > 8:
            lines.append(f"{len(trials) - 8} earlier variants in {method.id}; use the complete experiment index and inspect_hypothesis for details.")
        for trial in trials[-8:]:
            lines.append(f"#{trial.sequence} {trial.variant} vs {trial.control} (baseline v{trial.baseline_version}): "
                         f"{trial.status} {trial.time_s if trial.time_s is not None else ''} {trial.integration} {trial.outcome[:220]}")
        return "\n".join(lines)

    def _evidence_statuses(self, legacy: dict[int, str]) -> dict[int, str]:
        statuses = {n: status for n, status in legacy.items() if 0 < n <= self.legacy_through}
        statuses.update((e.sequence, e.status) for d in self.directions for m in d.sessions for e in m.experiments)
        return {n: s for n, s in statuses.items() if s not in {"running", "proposed"}}

    def _read_findings(self, rows: list, statuses: dict[int, str]) -> dict[str, dict[int, str]]:
        """Stage references until the entire planning decision passes validation."""
        if not isinstance(rows, list):
            raise ValueError("findings must be a list")
        direction_ids = {d.id for d in self.directions}
        pending: dict[str, dict[int, str]] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Each finding needs direction, experiment and implication")
            target = _text(row, "direction")
            n = row.get("experiment")
            if target not in direction_ids or type(n) is not int or n not in statuses:
                raise ValueError("Link a known direction to a completed experiment in this session")
            pending.setdefault(target, {})[n] = _text(row, "implication", 350)
        return pending

    def apply(self, reply: str, root: Path, sequence: int, version: int, goal: str = "optimize",
              reads: set[str] | None = None, legacy_statuses: dict[int, str] | None = None) -> Experiment | None:
        """Validate one planning decision completely before changing the tree."""
        try:
            data = json.loads(reply.strip().removeprefix("```json").removesuffix("```").strip())
        except ValueError as error:
            raise ValueError("Return a single JSON action object") from error
        if not isinstance(data, dict):
            raise ValueError("Return one JSON action object")
        action = _text(data, "action")
        if not self.directions and action != "plan":
            raise ValueError("Start with the code map and a plan of broad directions")
        result = None
        if "findings" in data and action not in {"experiment", "close_method", "close_direction"}:
            raise ValueError("Attach findings to an experiment or closure decision")
        if action in {"plan", "add_direction"}:
            if action == "plan" and self.directions:
                raise ValueError("The initial plan already exists")
            rows = data.get("directions")
            if not isinstance(rows, list) or not rows:
                raise ValueError("directions must be a non-empty array")
            new = []
            titles = {d.title.casefold() for d in self.directions}
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("Each direction needs a title and question")
                title = _text(row, "title", 180)
                if title.casefold() in titles:
                    raise ValueError("Use distinct broad directions")
                titles.add(title.casefold())
                new.append(Direction(f"D{len(self.directions) + len(new) + 1}", title, _text(row, "question", 500),
                                     prediction=_text(row, "prediction", 350)))
            if action == "plan":
                overview = _text(data, "overview", 1800)
                self._update_map(data, root, reads)
                self.overview = overview
                self.directions.extend(new)
            elif data.get("insert_next") is True and self.current is not None:
                cur_index = self.directions.index(self.current)
                self.directions[cur_index + 1:cur_index + 1] = new
            else:
                self.directions.extend(new)
        elif action == "update_map":
            overview = _text(data, "overview", 1800) if "overview" in data else self.overview
            self._update_map(data, root, reads)
            self.overview = overview
        else:
            direction = self.current
            if direction is None or direction.id != data.get("direction"):
                raise ValueError(f"Work in plan order. Required direction: {direction.id if direction else 'none'}.")
            trial = self.current_experiment
            if trial and trial.status == "running":
                raise ValueError("Finish the running experiment before choosing another action")
            statuses = self._evidence_statuses(legacy_statuses or {})
            findings = self._read_findings(data.get("findings", []), statuses)
            method = direction.method
            if action == "experiment":
                title = _text(data, "method", 180)
                if method and title != method.title:
                    raise ValueError("Continue the active method by name or close it with evidence first")
                kind = _text(data, "kind")
                if kind not in {goal, "diagnose"}:
                    raise ValueError(f"Use {goal} or diagnose for this contract")
                result = Experiment(sequence, _text(data, "variant", 500), _text(data, "control", 350),
                                    _text(data, "check", 600), kind, version)
                if "reason" in data:
                    result.reason = _text(data, "reason", 350)
                if any(e.stalled and e.variant.casefold() == result.variant.casefold() and e.baseline_version == version
                       and e.control.casefold() == result.control.casefold() for m in direction.sessions for e in m.experiments):
                    raise ValueError("This variant stalled on the same control. Choose a different test or use a changed control.")
                alternatives = data.get("alternatives", [])
                if not isinstance(alternatives, list) or any(
                    not isinstance(v, str) or not v.strip() or len(v) > 500 for v in alternatives
                ):
                    raise ValueError("alternatives must be a list of concrete variant names")
                if method is None:
                    method = MethodSession(f"{direction.id}.S{len(direction.sessions) + 1}", title)
                    direction.sessions.append(method)
                remaining = dict.fromkeys([*method.remaining_variants, *(v.strip() for v in alternatives)])
                remaining.pop(result.variant, None)
                method.remaining_variants = list(remaining)
                method.experiments.append(result)
            elif action in {"close_method", "close_direction"}:
                if action == "close_method" and (method is None or data.get("session") != method.id):
                    raise ValueError("Specify the active method session ID")
                if action == "close_direction" and method is not None:
                    raise ValueError("Close the current method before closing its parent direction")
                sessions = [method] if method is not None else direction.sessions
                local = {e.sequence for s in sessions for e in s.experiments if e.sequence in statuses}
                if not local:
                    raise ValueError("Complete a focused experiment in this direction before closing it. A read-only check is sufficient.")
                eligible = set(local)
                eligible.update(direction.findings)
                eligible.update(findings.get(direction.id, {}))
                evidence = data.get("evidence")
                if not isinstance(evidence, list) or not evidence or any(
                    type(n) is not int or n not in eligible or n not in statuses for n in evidence
                ):
                    raise ValueError("Cite completed experiments belonging to this node or link their implications in findings")
                status = data.get("status")
                if status not in {"resolved", "blocked", "inconclusive"}:
                    raise ValueError("Use resolved, blocked or inconclusive and explain the evidence")
                decisive = {n for n in eligible if statuses.get(n) in {"diagnosed", "verified", "falsified", "accepted"}}
                if local.isdisjoint(evidence):
                    raise ValueError("Include evidence from a completed experiment in this direction")
                if status == "resolved" and decisive.isdisjoint(evidence):
                    raise ValueError("Inconclusive or blocked work alone cannot establish resolution")
                node = method if method is not None else direction
                conclusion = _text(data, "conclusion")
                if status == "blocked":
                    conclusion += " External prerequisite: " + _text(data, "needed", 380)
                if status == "inconclusive":
                    if not any(n in local and statuses[n] == "inconclusive" for n in evidence):
                        raise ValueError("Cite the inconclusive local experiment and explain the remaining uncertainty")
                    conclusion += " Remaining uncertainty and alternatives: " + _text(data, "remaining", 500)
                if status == "resolved" and method and method.remaining_variants:
                    exclusions = data.get("ruled_out", [])
                    if not isinstance(exclusions, list) or any(not isinstance(v, dict) for v in exclusions):
                        raise ValueError("ruled_out must list a variant, a reason and a completed experiment number")
                    rulings = []
                    for row in exclusions:
                        variant = _text(row, "variant", 500)
                        if type(row.get("evidence")) is not int or row["evidence"] not in decisive:
                            raise ValueError("Each ruled-out variant must cite decisive local or linked evidence")
                        rulings.append({"variant": variant, "reason": _text(row, "reason"), "evidence": row["evidence"]})
                    if {r["variant"] for r in rulings} != set(method.remaining_variants):
                        raise ValueError("Test the outstanding variants or account for each in ruled_out")
                    method.ruled_out.extend(rulings)
                    method.remaining_variants.clear()
                node.status, node.conclusion, node.evidence = status, conclusion, list(evidence)
            else:
                raise ValueError(f"Unknown exploration action: {action}")
            for d in self.directions:
                if d.id in findings:
                    d.findings.update(findings[d.id])
        self.revision += 1
        return result

    def finish_repair(self, sequence: int) -> None:
        for node in self.directions:
            if node.status == "open":
                for item in [*node.sessions, node]:
                    if item.status == "open":
                        item.status = "superseded"
                        item.conclusion = f"Experiment #{sequence} repaired the reproduced failure and passed consolidation."
                        item.evidence = [sequence]
        self.revision += 1

    def _update_map(self, data: dict, root: Path, reads: set[str] | None) -> None:
        rows = data.get("code_map")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Provide code_map entries for the observed workload path")
        entries = {(entry.path, entry.symbol): entry for entry in self.code_map}
        observed = {(root / path).resolve() for path in reads} if reads is not None else None
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Each code map entry needs path, symbol, role and flow")
            path = _text(row, "path", 500)
            if observed is not None and (root / path).resolve() not in observed:
                raise ValueError(f"Read the relevant range of {path} before recording its architecture")
            digest = self._digest(root, path)
            resolved = (root / path).resolve()
            if resolved.is_relative_to(root.resolve()):
                path = resolved.relative_to(root.resolve()).as_posix()
            else:
                path = resolved.as_posix()
            symbol = _text(row, "symbol", 180)
            entries[path, symbol] = MapEntry(path, symbol, _text(row, "role", 400), _text(row, "flow", 400), digest)
        self.code_map = list(entries.values())
        self.map_dirty = True

    def record(self, sequence: int, status: str, outcome: str, time_s: float | None) -> None:
        # A pre-v3 checkpoint may have an interrupted trial in a later direction.
        for direction in self.directions:
            for method in direction.sessions:
                for trial in reversed(method.experiments):
                    if trial.sequence == sequence:
                        trial.status, trial.outcome, trial.time_s = status, outcome[:1200], time_s
                        if trial.stalled and status == "inconclusive":
                            self._check_stalled_method(direction, method)
                        self.revision += 1
                        return

    @staticmethod
    def _check_stalled_method(direction: Direction, method: MethodSession) -> None:
        recent = method.experiments[-2:]
        if len(recent) < 2 or not all(e.stalled and e.status == "inconclusive" for e in recent):
            return
        if recent[0].baseline_version != recent[1].baseline_version:
            return
        method.status = "inconclusive"
        method.evidence = [e.sequence for e in recent]
        method.conclusion = "Two experiments returned to planning after repeated observations. Remaining variants are untested."
        # Give a different method a chance on this baseline before advancing.
        methods = direction.sessions[-2:]
        if len(methods) != 2 or not all(m.status == "inconclusive" and len(m.experiments) >= 2
                                       and all(e.stalled and e.baseline_version == recent[-1].baseline_version
                                               for e in m.experiments[-2:]) for m in methods):
            return
        direction.status = "inconclusive"
        direction.evidence = [n for m in methods for n in m.evidence]
        direction.conclusion = "Two successive methods stalled after replanning. The prediction remains unverified."


INITIAL_PLAN = """
Before choosing directions, gather real runtime evidence alongside the code architecture:
1. Inspect the baseline execution log and any logs/summaries produced by the baseline measurement
   to see every timing breakdown, stage/pass count, state/payload size, and allocation/I/O/transfer
   counter the program already reports.
2. Search the codebase for existing built-in profiling, statistics, or stage-timing switches/hooks.
   If baseline logs do not already break down where measured time goes, run one lightweight
   read-only profile or stats pass with run_diagnostic (never editing source files in planning mode)
   so your plan is anchored in measured per-stage time and execution counts rather than guesses.
3. Inspect the measured workload's hot-path implementation (entry points, owners, data flow,
   interfaces) AND any supplied reference implementations, faster modes, profiles, or comparison
   benchmarks. Read the relevant range of each cited file with read_file (use generous slices up
   to ~500 lines so you see full functions and loops in one read) before recording a map entry.
   Perform an explicit SUBTRACTION-FIRST STRUCTURAL CONTRAST between any slower path and any
   faster mode or supplied reference across every major structural dimension: stage/pass/suspend
   count, per-item hot state/frame byte size, execution/invocation counts, inner-loop branching
   or dispatch overhead, and caching/granularity/batching/transfer policy. Ask: what extra stages,
   unused branches, oversized live state, or redundant work exist on the slow path that can be
   REMOVED or COLLAPSED (not patched around with extra layers)? Record key reference files in
   code_map alongside project files.
4. Decompose the plan into sharp, mechanism-specific architectural milestones (never one catch-all
   bucket, and NEVER split tightly coupled edits that must land together for hot state size or
   stage count to collapse into separate isolated directions that each regress on their own).
   Order directions strictly by MEASURED time ceiling on the contract metric (largest dominant cost
   centers and structural architectural gaps first — never place a 5% secondary tweak ahead of a
   30–50% primary bottleneck).
Name each direction's mechanism, deciding question, and observable prediction. Final acceptance
belongs to the existing contract. If an unavailable external prerequisite prevents even mapping
the project or forming a plan, report BLOCKED: with the concrete condition. Start with:
{"action":"plan","overview":"measured cost breakdown, module data flow, and major structural gaps vs references",
 "code_map":[{"path":"...","symbol":"...","role":"...","flow":"..."}],
 "directions":[{"title":"suspected mechanism","question":"what decision follows?",
                "prediction":"what measurable result would favor this explanation?"}]}
"""

PLANNING_PROTOCOL = """
The project has already been mapped. Use its recorded architecture and consult source at a
specific symbol when a changed file, proposed edit or unanswered question needs it.
The working tree at branch start is the harness-owned accepted baseline; pre-existing uncommitted
or untracked repository files are intentional baseline state, not branch contamination.
Return one JSON action for the required direction. Finish its methods and record its conclusion
before the harness advances to the next direction. Test a discriminating variant or make a focused
read-only check against applicable existing evidence for this direction. Carry results forward by reference.
Planning mode is read-only and has no edit or benchmark tools: once you identify a plausible high-impact
experiment, stop reading and return one JSON action immediately rather than trying to pre-verify every
implementation line before entering the execution branch.
Once completed evidence bounds a direction's maximum remaining cost as small relative to the
remaining objective gap, close the method and direction promptly as resolved and advance instead
of micro-tuning a low-ceiling stage. Likewise, if a direction has already run 3 or more experiments
yielding only marginal (<5%) gains or falsified/inconclusive results while a large objective gap
remains, close the current method and direction promptly with the bounded evidence so the harness
advances to the next untouched planned direction instead of grinding one exhausted direction.
After a major accepted win shifts the cost distribution,
take one focused breakdown before deep investment in secondary work so newly dominant bottlenecks
surface early.
If a probe stalls, try a different test of the same question. If practical alternatives are exhausted,
close the method and then the direction as inconclusive, citing the local trial and specifying
"remaining": what is unknown and why other variants cannot decide it with the current evidence.
Resume a method by its exact name. Use diagnosis when the result can distinguish mechanisms
or choose a candidate. After one diagnostic experiment localizes the mechanism, prefer a concrete
reversible source A/B candidate over chaining additional diagnose-only experiments in the same
method. If a reversible source A/B already answers the question, test it directly.
Match change scope to the remaining objective gap: when a large gap (for example >=1.3x) remains and
profiling or slow-vs-fast/reference comparison exposes structural overhead (redundant pipeline
stages/suspends, unused branches, oversized hot state/frame bytes, frequent inner-loop dispatches or
synchronizations, excessive small allocations/transfers), design a complete SUBTRACTION-FIRST
co-designed architectural milestone that removes/collapses those coupled overheads together rather
than bolting additive layers onto an already-bloated path or splitting interdependent pieces into
isolated tweaks that each fail alone. State the concrete structural invariant you expect to improve
(for example: state size drops, stage count drops, hot invocation or transfer count drops) so the
branch can verify it immediately in its fast inner loop before running full run_target. Record
explicit controls, including version and
conditions; reference earlier experiments by #N. For kind="optimize", keep "check" focused on
run_target verification and contract metric comparison against the control — do NOT require
extra post-hoc captures, disassembly, or forensic re-runs inside an optimize branch check
(use a separate diagnose experiment only when attribution is genuinely needed).
Record each materially distinct A/B as its own
experiment. Use the existing map and evidence. Read exact source ranges for edits or unresolved facts.
{"action":"experiment","direction":"<direction>","method":"...","kind":"optimize|diagnose|repair",
 "control":"...","variant":"...","check":"...","reason":"why this experiment now",
 "alternatives":["another meaningful small variation"]}
On an experiment or closure action, optionally attach findings for any affected direction:
"findings":[{"direction":"D2","experiment":1,"implication":"what this completed result implies for D2"}].
An experiment runs once. Reference it across directions when its controls, baseline and workload
support the inference. A failed probe establishes a limitation of the probe, not a performance bound.
Keep outstanding variants short and concrete. Select one by its exact variant name to test it.
Before ending a method, consider untested variants, failures and plausible improvements.
{"action":"close_method","direction":"<direction>","session":"active method ID","status":"resolved|blocked|inconclusive",
 "evidence":[1],"conclusion":"what the local evidence establishes, remaining alternatives or an external blocker"}
Then open another method using experiment, or close the direction with close_direction, the same
status, evidence and conclusion fields, explaining why no useful methods remain. A blocked method
leaves alternatives open. For blocked, also specify "needed" with the unavailable external condition.
To close a resolved method with outstanding variants, list each in "ruled_out" with its "variant",
"reason" and one completed "evidence" experiment number that makes the test unnecessary.
For a newly discovered dominant mechanism outside the current direction, use add_direction with
title, question and prediction in directions — pass "insert_next": true when measured evidence
shows it has a higher ceiling than later queued directions so it runs immediately after the
current direction closes (and close any low-ceiling current direction promptly).
Refresh changed architecture using update_map with code_map entries. Meeting a performance target
is a milestone; finish coverage of the planned directions. Only the harness measures acceptance.
"""
