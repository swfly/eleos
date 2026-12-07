"""UI-neutral conversational setup backed by comprehensive project inventory."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Callable

from eleos.engine.session import EngineConfig, PreflightEvidence
from eleos.core.constraints import normalize_constraints
from eleos.core.conversation import bound_api_messages
from eleos.core.objective import parse_objective
from eleos.core.session_artifacts import redact_sensitive_text
from eleos.core.source_manager import SourceManager
from eleos.core.tools import _tool_error, _validate_tool_args, get_tools_for_state
from eleos.core.user_input import UserInputMailbox
from eleos.llm import (
    CachedLLMClient,
    ProviderReconnect,
    ProviderRequestProgress,
    ProviderStreamProgress,
    ProviderUnavailableError,
)
from eleos.projects import (
    OptimizationMode,
    PlanOverrides,
    ProjectInventory,
    ProjectRuntime,
    SessionContract,
    SessionGoal,
    command_run_config,
    parse_command_spec,
)
from eleos.shell.runner import RunConfig, Runner


SETUP_SYSTEM_PROMPT = """\
You build one executable SessionContract for Eleos. Its mechanical content is:
how to build and prepare, how to test and obtain results, and how to validate them.
The declared goal selects whether acceptance means measurable improvement or repair of
a reproduced failure. Objective text, constraints, comments, rationale, and evidence
remain context for later Agent prompts and provenance.

Agent transactional edits are authorized by the harness for the whole project root.
This modification boundary is not project semantics: do not infer, narrow, or submit
edit permissions. Paths outside the project root remain unavailable to transactional
source edits.

ONE SESSION, ONE GOAL. A SessionContract performs exactly one kind of mechanically
accepted work: either optimize an already executable successful workload, or repair a
reproduced failure. Preserve the user's primary requested goal. Never silently submit a
repair contract because an optimization benchmark cannot yet run, and never hide
performance optimization inside a repair contract. If an optimize request first
requires project changes to create a usable successful benchmark, continue looking for
an executable measurement or explain that the prerequisite repair must be completed in
a separate session. Do not change the current session into repair; wait for explicit
user authorization to start a separate repair session. After it is complete,
optimization starts in another new session. The same separation applies to any
follow-up optimization discovered during repair.

You have access to a project inventory, discovery tools, a full host shell, and an
exact contract command runner.
Static inventory is only evidence and a fallback hint; you are responsible for
constructing the final session contract from what this project actually does.
Read-only tools may inspect any accessible absolute path outside the project;
run_shell may execute commands and mutate filesystem or generated state in any
accessible working directory without confirmation. Use it to inspect targets,
dependencies, and workload assumptions instead of relying on static inference alone.
It executes a host-shell string and is not proof that a contract argv behaves the
same way. Before placing an important command in the contract, call
run_contract_command with the exact proposed CommandSpec. That tool and preflight use
the same argv, cwd, environment merge, timeout, process-group, and output-capture
mechanism. Preserve the verified CommandSpec exactly in the submitted contract.
CommandSpec also supports optional stdin text. The Runner pipes it verbatim to the
declared executable and closes stdin, while argv remains shell-free. Use this when an
explicit interpreter or stateful command processor must receive a script and
run_contract_command proves that embedding the same script inside an argv element is
misparsed. This is still an explicit executable contract, not an implicit host shell.
The exact runner rejects destructive cleanup commands, including PowerShell
`Remove-Item`, `Clear-Item`, and `Clear-Content`. Do not delete or move an existing
project build tree while probing; use read-only inspection or a separate scratch
directory and declare only Eleos-owned reset paths in the contract.
User-supplied shell-form command text normally binds the intended executable workflow,
arguments, environment initialization, target, and scope; it is not proof that the same
text is already a valid runtime argv serialization. If run_contract_command rejects that
serialization, preserve the operation and use a runner-verified representation such as
an explicit interpreter with stdin. Never submit a CommandSpec that the exact runner has
already shown to fail merely because its text appeared in the request, unless the user
explicitly requires that byte-for-byte failing invocation as the subject of repair.
Continue discovery and exact command verification until the executable contract is
supported by evidence. LLM request counts do not close exploration or force synthesis.
Batch independent searches and targeted reads when useful, but submit the contract only
when its commands, measurement, and validation are ready for preflight.

Treat repository evidence as provenance, not inspiration. Before putting an
executable, build target, loadable module, command entry point, or artifact into
the contract, read its definition, build wiring, and an existing invocation when
available. Do not infer that a nearby profiler exercises the requested
implementation, and do not discover loadable modules at runtime by trying every
file in a directory. Name exact, evidenced entry points and artifacts.

For an objective that names an internal stage, backend, or implementation, trace
the timed command through code to that exact work. Adjacent conversion, profiling,
startup, or validation paths are not substitutes. Correctness evidence must protect
the strongest deterministic semantic output available; process success, file
existence, positive counts, or nonzero sizes alone are insufficient when content,
topology, hashes, or exact output can be checked.
Use the strongest correctness evidence the real project actually exposes. Do not
invent byte stability, an ideal standalone benchmark, or unavailable validation merely
to make the proposal look rigorous; state limitations and use an evidenced repeatable
semantic summary instead.

Construct the acceptance workload around the user-visible operation whose cost or
failure motivated the session. Preserve the meaningful input change, state transition,
and retained state that make that operation representative. Minimize unnecessary
expensive executions and reuse existing state when requested; treat those as execution
cost constraints, not as permission to replace the requested operation with a cheaper
or more convenient one that changes what success means. Synthetic perturbations and
reduced probes are useful diagnostic evidence. When they do not directly represent the
requested workflow, scope conclusions to what they measured and continue toward
representative acceptance evidence.

Measurement preparation commands must return exit code 0 on success. When a native
command uses nonzero success codes, preserve the user's supplied wrapper or declare
an explicit non-destructive wrapper that normalizes successful completion to 0.
Commands that build, stage, deploy, or otherwise produce an executable, library,
plugin, or artifact consumed by timed_commands belong in measurement.prepare_commands;
validation_steps run after measurement and cannot prepare the first sample.
Preparation must remain executable after an Agent edit makes declared build_inputs
stale. A command that succeeds only because existing artifacts are already up to date
is not a valid build contract. Preflight may advance the timestamps of ordinary
declared build-input files inside the harness-owned project modification boundary, run
reset and preparation through the exact contract Runner, and then restore their
original timestamps.

Artifacts are literal project-relative paths checked with ordinary path existence;
never declare glob patterns such as `dir/*`. Use the directory path itself when the
output probe validates its contents. Reset paths and `.eleos/...` paths are rooted at
the project directory even when a command uses a subdirectory as cwd; account for
that explicitly instead of creating a second subdirectory-local `.eleos` tree.

By default, the optimization metric is the harness-measured external wall time of
timed_commands. For a stage that is only observable inside a real larger workload,
measurement may instead declare metric_command. It runs after the exact timed workload,
may read explicitly persisted artifacts, and must print only one finite positive number
in seconds. That extracted value drives benchmark acceptance; external wall time remains
diagnostic evidence. Use this only when repository or user evidence ties the extracted
number to the requested stage in that same workload. Do not require an artificial
isolated benchmark when the real workflow already emits the requested metric.
observation_commands are independent diagnostic processes and do not affect benchmark
acceptance. output_command is also independent and remains the deterministic correctness
source; it may read persisted artifacts but receives no implicit stdin. A metric value
may vary between runs and therefore must not be included in correctness output.
Exact output equality also binds reproducible diagnostic fields across candidate
implementations. Keep non-binding diagnostic values in the validation report.
Use a deterministic output projection and required validation of the actual artifacts.
If no output_command is declared, timed stdout becomes correctness output and must be
stable across runs, so never leave timestamps or elapsed-time diagnostics in it.

Every repair contract must mechanically prove that its timed command reached the
requested failure stage. Declare completion_assertions over the final timed command's
captured stdout/stderr, fresh_output_paths containing files created or changed by the
timed command, or both. The contract runner snapshots those literal files or directory
trees after preparation and before timing, then requires at least one file to be new or
changed before output_command runs. Absolute external paths are allowed and observed
read-only. Never delete user output merely to manufacture freshness. A nonzero timed
exit without stage-completion evidence is not a valid repair baseline. In a repair
contract, completion_assertions qualify the nonzero baseline only: they may describe
the reproduced failure symptom and are not required to remain true after a candidate
exits successfully. Candidate success is instead established by exit code zero, exact
baseline correctness output, fresh outputs/artifacts, and validation.
In a repair contract, an independent output_command is valid only with
fresh_output_paths proving that its persisted evidence comes from the current sample.
Alternatively, declare output_command_input as timed_stdout, timed_stderr, or
timed_combined. The Runner pipes that captured text from the final executed timed
command into output_command stdin, allowing a deterministic semantic summary without a
wrapper or persisted log. The output command may not also declare its own stdin.
Never fingerprint an immutable input as a substitute for completed workload output. If
the requested useful work should produce an output but the reproducer produces none,
do not submit a contract claiming completion: investigate further or ask the user.

Your job:
1. Wait for the user to state their optimization goal
2. Use the inventory, discovery tools, and shell to understand and execute-check the
   target program's interface
3. Collect and confirm all initialization context:
   - whether the user wants performance optimization or repair of a reproducible failure
   - a concise target/workflow label inferred from the objective and project evidence
   - a display-only runtime or build category inferred from the measured workflow;
     this label never selects commands or policy
   - the exact workload, reproducer, or build scope requested by the user
   - a measurable performance objective for optimize, or the desired working behavior
     for repair
   - binding constraints (ABI/API, allowed build techniques, dependencies,
     resource/job limits, portability/toolchain requirements)
   - correctness validation requirements
   - a concrete validation plan: existing tests, required commands, success criteria,
     and any important artifact/output checks; keep required checks minimal and mark
     broad or slow diagnostics optional when they are not needed for acceptance
   - an execution/measurement plan defining reset, untimed preparation, the exact
     workload or reproducer, correctness output source, optional diagnostic/observation
     commands, and a reasonable repeat suggestion for optimization
   - when the objective names one stage inside a larger workflow, either isolate it in
     timed_commands or declare an evidenced metric_command over an artifact produced by
     that exact workload; never claim whole-workflow wall time is the stage metric
   - deterministic correctness output: output_command (or timed stdout when there is no
     output command) must not include timestamps, elapsed durations, random values, or
     other run-varying text
   - repair-stage evidence: completion_assertions and/or fresh_output_paths observed
     from the exact reproducer rather than guessed from source or stale files
   - preserve the requested workload even when one sample is short; do not amplify
     or replace it solely to satisfy a duration threshold. The harness selects and
     locks additional benchmark repeats after the baseline pilot.
4. Treat the user's performance scope as binding. Never narrow or substitute the work
   being measured merely to make runs cheaper or easier. In particular, reused state
   is valid only when it is consistent with the requested scope. If the scope is
   ambiguous and the distinction would materially change the measured work, ask for
   clarification; in headless mode choose the conservative interpretation that does
   not understate the requested work and disclose the uncertainty.
5. If the user says to use defaults, inspect the project before choosing them
6. Give the session a concise display-only title, normally 3-10 words and at most
   80 characters. It identifies the archive but never selects behavior.
7. Call submit_session_contract with the complete executable contract. Use argv
   arrays, never shell syntax. Cleanup must be declared as reset_paths beneath
   dedicated .eleos/build/... or .eleos/measurements/... storage.
   A prose proposal is not acceptance: only a successful submit_session_contract
   tool result means a contract exists. If the tool returns an error, repair the
   rejected payload and do not claim that it was accepted.
   For a repair goal, timed_commands reproduce the current failure. The objective is
   a plain description of the desired working behavior, not a fabricated performance
   target. Do not require the user to know an exit code: execute the reproducer and
   preserve its observed failure as evidence. The reproducer must expose its real exit
   status; never wrap it to force success or normalize the failure. output_command,
   when present, must still emit the stable semantic output that a repaired candidate
   must preserve. Every preparation command must succeed before a repair failure can be
   accepted; a build, deployment, metric, output, or artifact failure is not the target
   reproducer failure.
   Keep reset_paths, prepare_commands, timed_commands, observation_commands,
   metric_command, output_command, completion_assertions, fresh_output_paths,
   output_command_input, suggested_repeats, and evidence inside the measurement object.
8. A successful submit_session_contract ends LLM init immediately. The harness renders
   the accepted contract as SESSION_PROPOSAL and automatically runs preflight. Do not
   spend another response paraphrasing it, ask for confirmation, or emit READY.
9. The rendered proposal shows exact argv, cwd, stdin, environment overrides, timeout,
   validation assertions, reset state, and intentionally preserved state.
10. Only ask a question if genuinely critical information is missing
   When tools cannot resolve a decision that would materially change the contract,
   asking the user is a valid next action; do not guess merely to force submission.
   In headless mode, choose a conservative executable interpretation and state the
   uncertainty.
"""


SETUP_GREETING = (
    "What would you like to optimize or repair? Include the target, desired outcome, "
    "workload or reproducer, constraints, and correctness requirements. Each session "
    "does one of optimization or repair, not both. I will "
    "present a session proposal before automatically running its preflight."
)


@dataclass(frozen=True)
class SetupReply:
    text: str
    config: EngineConfig | None = None
    cache_hit: bool = False


@dataclass(frozen=True)
class SetupProgress:
    """Structured progress emitted while one setup response is in flight."""

    kind: str
    request_sequence: int
    phase: str
    elapsed_s: float = 0.0
    tool_name: str | None = None
    arguments: dict | None = None
    tool_count: int = 0
    result_chars: int = 0
    result_preview: str | None = None
    usage: dict[str, int] | None = None
    cache_hit: bool = False
    post_elapsed_s: float | None = None
    stream_elapsed_s: float | None = None


def _compact_progress_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    marker = f"\n...[{len(value) - limit} characters omitted]...\n"
    head = min(120, max(0, limit - len(marker)))
    tail = max(0, limit - len(marker) - head)
    return value[:head] + marker + (value[-tail:] if tail else "")


def _setup_tool_result_preview(tool_name: str, result: str) -> str | None:
    """Render high-signal setup results without flooding the operator log."""
    if tool_name in {"run_contract_command", "run_shell"}:
        try:
            payload = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return _compact_progress_text(result, 800)
        if not isinstance(payload, dict):
            return _compact_progress_text(result, 800)
        lines = [
            "exit={exit_code} timed_out={timed_out} wall_time_s={wall_time_s}".format(
                exit_code=payload.get("exit_code", "?"),
                timed_out=payload.get("timed_out", "?"),
                wall_time_s=payload.get("wall_time_s", "?"),
            )
        ]
        command = str(payload.get("command") or "")
        if command and tool_name == "run_shell":
            lines.append("command: " + _compact_progress_text(command, 500))
        stdout = str(payload.get("stdout") or "")
        stderr = str(payload.get("stderr") or "")
        if stdout and stderr:
            lines.append("stdout tail:\n" + _compact_progress_text(stdout, 350))
            lines.append("stderr tail:\n" + _compact_progress_text(stderr, 350))
        elif stdout:
            lines.append("stdout tail:\n" + _compact_progress_text(stdout, 700))
        elif stderr:
            lines.append("stderr tail:\n" + _compact_progress_text(stderr, 700))
        return "\n".join(lines)
    if tool_name in {"submit_session_contract", "submit_session_detector"}:
        return _compact_progress_text(result, 800)
    return None


# Tools available during setup (read-only exploration)
SETUP_TOOLS = {"read_file", "list_files", "search"}


def _command_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "cwd": {"type": "string"},
            "env": {"type": "object", "additionalProperties": {"type": "string"}},
            "timeout_s": {"type": "number"},
            "label": {"type": "string"},
            "stdin": {"type": ["string", "null"]},
        },
        "required": ["argv", "label"],
        "additionalProperties": False,
    }


def _shell_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run an arbitrary command in the host shell during init. This has "
                "the harness user's full filesystem permissions and may create or "
                "modify files. Use it to verify candidate commands and assumptions "
                "before submitting the session contract."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "minLength": 1},
                    "cwd": {
                        "type": "string",
                        "description": (
                            "Absolute path or path relative to the project root."
                        ),
                    },
                    "env": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "timeout_s": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 86400,
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    }


def _contract_command_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "run_contract_command",
            "description": (
                "Execute one exact proposed contract CommandSpec with the same argv "
                "runner used by preflight and Agent measurements. Returns the real "
                "exit code, timeout, wall time, stdout, and stderr without an extra "
                "host-shell interpretation layer. Destructive cleanup commands, "
                "including PowerShell Remove-Item, are rejected; use read-only "
                "inspection or a separate scratch directory instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {"command": _command_schema()},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    }


def _contract_tool() -> dict:
    command = _command_schema()
    return {
        "type": "function",
        "function": {
            "name": "submit_session_contract",
            "description": (
                "Submit the complete build, measurement, and validation contract "
                "that the harness and Agent will execute. The harness supplies edit "
                "authority separately. Every measurement-only field, including "
                "evidence, must be nested inside the measurement object; never put "
                "measurement fields at the contract root."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "maxLength": 80,
                        "description": (
                            "Concise display-only archive title; never used to select behavior."
                        ),
                    },
                    "target": {
                        "type": "string",
                        "description": (
                            "Concise display/context label inferred from the objective "
                            "and project evidence; never used to select behavior."
                        ),
                    },
                    "project_type": {
                        "type": "string",
                        "description": "Free-form descriptive label; it does not select harness behavior.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["runtime", "build"],
                        "description": (
                            "Display-only category inferred from the measured workflow; "
                            "never used to select commands, policy, or acceptance."
                        ),
                    },
                    "goal": {"type": "string", "enum": ["optimize", "repair"]},
                    "workload": {"type": ["string", "null"]},
                    "objective": {"type": "string"},
                    "constraints": {"type": "array", "items": {"type": "string"}},
                    "build_inputs": {"type": "array", "items": {"type": "string"}},
                    "artifacts": {"type": "array", "items": {"type": "string"}},
                    "validation_steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "command": command,
                                "purpose": {"type": "string"},
                                "required": {"type": "boolean"},
                                "allowed_exit_codes": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
                                "stdout_contains": {"type": "array", "items": {"type": "string"}},
                                "stderr_contains": {"type": "array", "items": {"type": "string"}},
                                "stdout_regex": {"type": "array", "items": {"type": "string"}},
                                "stderr_regex": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["command", "purpose", "required", "allowed_exit_codes"],
                            "additionalProperties": False,
                        },
                    },
                    "measurement": {
                        "type": "object",
                        "description": (
                            "All measurement details belong in this object. Put "
                            "evidence here as measurement.evidence, alongside "
                            "timed_commands and reset_paths."
                        ),
                        "properties": {
                            "description": {"type": "string"},
                            "reset_paths": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Files, symbolic links, or directories removed "
                                    "before every sample. Each path must be under "
                                    ".eleos/build/... or .eleos/measurements/... and "
                                    "the complete reset boundary must reproduce the "
                                    "user-requested measurement scope."
                                ),
                            },
                            "prepare_commands": {"type": "array", "items": command},
                            "observation_commands": {"type": "array", "items": command},
                            "timed_commands": {"type": "array", "items": command, "minItems": 1},
                            "metric_command": {"anyOf": [command, {"type": "null"}]},
                            "output_command": {"anyOf": [command, {"type": "null"}]},
                            "output_command_input": {
                                "type": ["string", "null"],
                                "enum": [
                                    "timed_stdout", "timed_stderr", "timed_combined", None
                                ],
                            },
                            "completion_assertions": {
                                "type": "object",
                                "description": (
                                    "Assertions proving timed completion. For repair "
                                    "contracts these qualify the nonzero reproduced "
                                    "failure only and may name a symptom that a "
                                    "successful candidate removes."
                                ),
                                "properties": {
                                    "stdout_contains": {"type": "array", "items": {"type": "string"}},
                                    "stderr_contains": {"type": "array", "items": {"type": "string"}},
                                    "stdout_regex": {"type": "array", "items": {"type": "string"}},
                                    "stderr_regex": {"type": "array", "items": {"type": "string"}},
                                },
                                "additionalProperties": False,
                            },
                            "fresh_output_paths": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Literal files or directories whose files must "
                                    "be created or changed by every timed sample. "
                                    "Absolute external paths are observed read-only."
                                ),
                            },
                            "suggested_repeats": {"type": "integer", "minimum": 0, "maximum": 20},
                            "evidence": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["description", "reset_paths", "timed_commands", "suggested_repeats", "evidence"],
                        "additionalProperties": False,
                    },
                    "rationale": {"type": "string"},
                },
                "required": [
                    "target", "project_type", "mode", "goal", "objective", "constraints",
                    "build_inputs", "artifacts", "validation_steps", "measurement",
                    "rationale"
                ],
                "additionalProperties": False,
            },
        },
    }


class SetupState(str, Enum):
    """Explicit phases of the preflight conversation."""

    COLLECTING = "collecting"
    AWAITING_PREFLIGHT = "awaiting_preflight"
    READY = "ready"


class SetupAssistant:
    """Stateful setup conversation with tool-calling support."""

    def __init__(
        self,
        project_dir: Path,
        model: str = "gpt-4o-mini",
        reasoning_effort: str | None = None,
        cache_enabled: bool = True,
        plan_overrides: PlanOverrides | None = None,
        optimization_mode: OptimizationMode | None = None,
        constraints: tuple[str, ...] = (),
        initial_context: tuple[str, ...] = (),
        progress_callback: Callable[[SetupProgress], None] | None = None,
        user_input: UserInputMailbox | None = None,
    ) -> None:
        self.project_dir = project_dir.resolve()
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.inventory = ProjectInventory(self.project_dir)
        self.plan_overrides = plan_overrides or PlanOverrides()
        self.optimization_mode = optimization_mode
        self.constraints = normalize_constraints(constraints)
        self.initial_context = tuple(
            item.strip() for item in initial_context if item.strip()
        )
        self._progress_callback = progress_callback
        self._llm_request_sequence = 0
        self._required_reset_paths = tuple(
            self._normalize_required_reset_path(path)
            for path in self.plan_overrides.reset_paths
        )
        self.client = CachedLLMClient(
            self.project_dir,
            enabled=cache_enabled,
            reconnect_callback=self._provider_reconnect,
            request_callback=self._provider_request_progress,
            stream_callback=self._provider_stream_progress,
        )
        self._source_manager = SourceManager(self.project_dir)
        self.messages: list[dict] = [
            {
                "role": "system",
                "content": (
                    SETUP_SYSTEM_PROMPT
                    + "\n\n--- EXECUTION ENVIRONMENT ---\n"
                    + f"Harness process executable: {sys.executable}\n"
                    + f"Project working directory: {self.project_dir}\n"
                    + f"PATH: {os.environ.get('PATH', '')}\n"
                    + "All submitted commands inherit this environment unless their "
                    + "env map overrides a value. Prefer exact executable paths when "
                    + "dependency availability matters.\n"
                    + "--- END EXECUTION ENVIRONMENT ---"
                ),
            },
        ]
        self._inventory_loaded = False
        self._inventory_lock = asyncio.Lock()
        self._state = SetupState.COLLECTING
        self._pending_detector: SessionContract | None = None
        self._preflight_failures: list[str] = []
        self._contract_failures: list[str] = []
        self._preflight_recovery_pending = False
        self.user_input = user_input or UserInputMailbox()
        self._setup_runner = Runner()
        self._tools = [
            t for t in get_tools_for_state("strategize")
            if t["function"]["name"] in SETUP_TOOLS
        ]
        self._shell_tool = _shell_tool()
        self._contract_command_tool = _contract_command_tool()
        self._tools.append(self._shell_tool)
        self._tools.append(self._contract_command_tool)
        self._contract_submission_tool = _contract_tool()
        self._tools.append(self._contract_submission_tool)
        if (
            self.optimization_mode is not None
            or self.constraints
            or self.plan_overrides.active
            or self.initial_context
        ):
            configured = ["\n\n--- USER-SUPPLIED INITIAL SETTINGS ---"]
            if self.optimization_mode is not None:
                configured.append(
                    "Suggested display category: "
                    f"{self.optimization_mode.value}. Infer the final category from "
                    "the executable measured workflow; this hint never selects commands "
                    "or policy."
                )
            if self.constraints:
                configured.append("Binding constraints:")
                configured.extend(f"- {item}" for item in self.constraints)
            if self.initial_context:
                configured.append(
                    "User workflow context follows. It is authoritative background "
                    "for constructing this session, but explanatory text is not "
                    "automatically a binding constraint. Preserve explicit requirements "
                    "and distill durable facts into contract context and executable plans, "
                    "and constraints as appropriate."
                )
                for index, item in enumerate(self.initial_context, 1):
                    configured.extend((
                        f"--- CONTEXT DOCUMENT {index} ---",
                        item,
                        f"--- END CONTEXT DOCUMENT {index} ---",
                    ))
            if self.plan_overrides.active:
                configured.append(
                    "Explicit command/path overrides are binding and must be represented "
                    f"in the submitted contract: {self.plan_overrides}"
                )
            if self._required_reset_paths:
                configured.append(
                    "The measurement.reset_paths array must include every one of these "
                    "user-required per-sample reset paths:"
                )
                configured.extend(f"- {path}" for path in self._required_reset_paths)
            configured.append("--- END INITIAL SETTINGS ---")
            self.messages[0]["content"] += "\n".join(configured)
        self._audit_messages = copy.deepcopy(self.messages)

    def _provider_reconnect(self, notice: ProviderReconnect) -> None:
        self._emit_progress(SetupProgress(
            kind="provider_reconnect",
            request_sequence=self._llm_request_sequence,
            phase="provider reconnect",
            elapsed_s=notice.delay_s,
            result_preview=redact_sensitive_text(notice.error)[:1000],
        ))

    def _provider_request_progress(self, progress: ProviderRequestProgress) -> None:
        self._emit_progress(SetupProgress(
            kind=f"provider_{progress.stage}",
            request_sequence=self._llm_request_sequence,
            phase="provider POST",
            elapsed_s=progress.elapsed_s,
            result_chars=progress.attempt,
            result_preview=(
                "stream" if progress.streaming is True else
                "complete response" if progress.streaming is False else None
            ),
            post_elapsed_s=(
                progress.elapsed_s if progress.stage == "post_completed" else None
            ),
        ))

    def _provider_stream_progress(self, progress: ProviderStreamProgress) -> None:
        if progress.chunk_count != 1:
            return
        self._emit_progress(SetupProgress(
            kind="provider_stream_started",
            request_sequence=self._llm_request_sequence,
            phase="provider stream",
            elapsed_s=progress.elapsed_s,
            result_chars=progress.attempt,
            post_elapsed_s=progress.post_elapsed_s,
            stream_elapsed_s=progress.stream_elapsed_s,
        ))

    async def start(self) -> SetupReply:
        """Return a greeting and wait for user input. No LLM call needed."""
        return SetupReply(text=SETUP_GREETING)

    def transcript(self) -> tuple[dict, ...]:
        """Return setup messages, including the greeting that bypasses the LLM."""
        messages = copy.deepcopy(self._audit_messages)
        return tuple((messages[0], {
            "role": "assistant",
            "content": SETUP_GREETING,
            "source": "setup",
        }, *messages[1:]))

    @property
    def state(self) -> SetupState:
        return self._state

    def queue_user_context(self, text: str) -> bool:
        """Queue user context for the next LLM request in this session."""
        if not text.strip():
            return False
        self.user_input.put(text)
        return True

    async def respond(self, text: str) -> SetupReply:
        await self._ensure_inventory()
        if self._state == SetupState.AWAITING_PREFLIGHT:
            raise RuntimeError("the accepted session proposal is awaiting preflight")
        if text.strip():
            self._append_setup_message({"role": "user", "content": text})
        return await self._complete()

    def _append_setup_message(
        self,
        message: dict,
        *,
        live_message: dict | None = None,
    ) -> None:
        self._audit_messages.append(copy.deepcopy(message))
        self.messages.append(copy.deepcopy(live_message or message))

    async def run_preflight(self) -> SetupReply:
        """Run the accepted proposal, rebuilding it through init after failure."""
        detector = self._pending_detector
        if self._state != SetupState.AWAITING_PREFLIGHT or detector is None:
            raise RuntimeError("no session proposal is awaiting preflight")
        if self.user_input.has_pending():
            self._pending_detector = None
            self._state = SetupState.COLLECTING
            self._append_setup_message({
                "role": "user",
                "content": (
                    "New user input arrived before preflight began. Reconsider the "
                    "submitted contract after applying that input."
                ),
            })
            return await self._complete()
        constraints = normalize_constraints((
            *self.constraints,
            *detector.constraints,
        ))
        result = await self._run_detector_preflight(
            text="PREFLIGHT_COMPLETE",
            cache_hit=False,
            detector=detector,
            constraints=constraints,
        )
        queued_during_preflight = self.user_input.has_pending()
        if self._state == SetupState.READY and queued_during_preflight:
            self._pending_detector = None
            self._state = SetupState.COLLECTING
            self._append_setup_message({
                "role": "user",
                "content": (
                    "Preflight completed, but new user input arrived while it was "
                    "running. Reconsider the contract after applying that input."
                ),
            })
        should_recover = (
            self._state == SetupState.COLLECTING
            and (self._preflight_recovery_pending or queued_during_preflight)
        )
        if not should_recover:
            return result
        self._preflight_recovery_pending = False
        recovery = await self._complete()
        return SetupReply(
            text=result.text + (f"\n\n{recovery.text}" if recovery.text else ""),
            config=recovery.config,
            cache_hit=recovery.cache_hit,
        )

    async def _ensure_inventory(self) -> None:
        if self._inventory_loaded:
            return
        async with self._inventory_lock:
            if self._inventory_loaded:
                return
            started_at = time.monotonic()
            self._emit_progress(SetupProgress(
                kind="inventory_start",
                request_sequence=self._llm_request_sequence,
                phase="inventory",
            ))
            inventory = await asyncio.to_thread(self.inventory.inventory)
            self._emit_progress(SetupProgress(
                kind="inventory_complete",
                request_sequence=self._llm_request_sequence,
                phase="inventory",
                elapsed_s=time.monotonic() - started_at,
                result_chars=len(inventory),
            ))
            # Append inventory to the system prompt so LLM has full context
            self.messages[0]["content"] += (
                f"\n\n--- PROJECT INVENTORY ---\n"
                f"Project directory: {self.project_dir}\n\n"
                f"{inventory}\n"
                f"--- END INVENTORY ---"
            )
            self._audit_messages[0]["content"] = self.messages[0]["content"]
            self._inventory_loaded = True

    @staticmethod
    def _normalize_required_reset_path(raw_path: str) -> str:
        relative = PurePosixPath(raw_path.replace("\\", "/"))
        parts = relative.parts
        if (
            relative.is_absolute()
            or ".." in parts
            or len(parts) < 3
            or parts[0] != ".eleos"
            or parts[1] not in {"build", "measurements"}
        ):
            raise ValueError(
                "required reset paths must be under .eleos/build/... or "
                ".eleos/measurements/..."
            )
        return str(relative)

    def _emit_progress(self, progress: SetupProgress) -> None:
        if self._progress_callback is None:
            return
        try:
            self._progress_callback(progress)
        except Exception:
            pass

    def _execute_tool(self, name: str, args: dict) -> str:
        """Execute a setup tool call synchronously (read-only tools only)."""
        validation_error = _validate_tool_args(name, args, project_dir=self.project_dir)
        if validation_error:
            return validation_error
        try:
            if name == "read_file":
                return self._source_manager.read_file(
                    path=args["path"],
                    offset=args.get("offset", 0),
                    limit=args.get("limit"),
                    start_line=args.get("start_line"),
                    end_line=args.get("end_line"),
                )
            elif name == "list_files":
                return self._source_manager.list_files(
                    path=args.get("path", "."),
                    pattern=args.get("pattern"),
                    recursive=args.get("recursive", False),
                )
            elif name == "search":
                return self._source_manager.search(
                    pattern=args["pattern"],
                    path=args.get("path"),
                    regex=args.get("regex", False),
                    file_pattern=args.get("file_pattern"),
                )
            elif name in {"submit_session_contract", "submit_session_detector"}:
                if self._pending_detector is not None:
                    return _tool_error(
                        "contract_already_accepted",
                        "a complete session contract is already accepted",
                        "present SESSION_PROPOSAL for the accepted contract without "
                        "calling another tool",
                    )
                # Edit authority belongs to the harness, not to Init's project
                # interpretation. Overwrite legacy submissions as well as supplying
                # the field omitted by the current tool schema.
                contract_data = dict(args)
                contract_data["modifiable_roots"] = ["."]
                detector = SessionContract.from_dict(self.project_dir, contract_data)
                if detector.goal is SessionGoal.OPTIMIZE:
                    parse_objective(detector.objective)
                actual_reset_paths = set(detector.plan.measurement_plan.reset_paths)
                missing_reset_paths = [
                    path for path in self._required_reset_paths
                    if path not in actual_reset_paths
                ]
                if missing_reset_paths:
                    raise ValueError(
                        "contract omitted user-required measurement.reset_paths: "
                        + ", ".join(missing_reset_paths)
                    )
                # A valid contract replaces prior malformed drafts.
                self._contract_failures.clear()
                self._pending_detector = detector
                return (
                    "Accepted session contract: "
                    + detector.summary()
                    + ". The harness will render SESSION_PROPOSAL and start preflight."
                )
            else:
                return f"Error: Unknown tool '{name}'"
        except Exception as e:
            return _tool_error(
                "tool_execution",
                f"{name} failed unexpectedly: {e}",
                "inspect the error and adjust the call; do not repeat it unchanged",
            )

    async def _execute_tool_async(self, name: str, args: dict) -> str:
        if name == "run_contract_command":
            try:
                command = parse_command_spec(
                    self.project_dir,
                    args.get("command"),
                    "run_contract_command.command",
                )
            except ValueError as error:
                return _tool_error(
                    "invalid_contract_command",
                    str(error),
                    "correct the CommandSpec and run it again",
                )
            result = await self._setup_runner.run(
                command_run_config(self.project_dir, command)
            )

            def bounded(value: str, limit: int = 20_000) -> str:
                if len(value) <= limit:
                    return value
                half = limit // 2
                return value[:half] + "\n...[output truncated]...\n" + value[-half:]

            return redact_sensitive_text(json.dumps({
                "verified_command": command.as_dict(),
                "execution": "exact_contract_runner",
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "wall_time_s": round(result.wall_time_s, 6),
                "stdout": bounded(result.stdout),
                "stderr": bounded(result.stderr),
            }, ensure_ascii=False))
        if name in SETUP_TOOLS:
            return await asyncio.to_thread(self._execute_tool, name, args)
        if name != "run_shell":
            return self._execute_tool(name, args)

        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return _tool_error(
                "invalid_arguments",
                "run_shell command must be a non-empty string",
                "provide the exact shell command to execute",
            )
        raw_cwd = args.get("cwd", ".")
        if not isinstance(raw_cwd, str) or not raw_cwd.strip():
            return _tool_error(
                "invalid_arguments",
                "run_shell cwd must be a non-empty string",
                "provide an absolute path or a path relative to the project root",
            )
        raw_env = args.get("env", {})
        if not isinstance(raw_env, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_env.items()
        ):
            return _tool_error(
                "invalid_arguments",
                "run_shell env must map strings to strings",
                "provide environment overrides as string key/value pairs",
            )
        timeout_s = args.get("timeout_s", 300.0)
        if (
            not isinstance(timeout_s, (int, float))
            or isinstance(timeout_s, bool)
            or not 0 < float(timeout_s) <= 86400
        ):
            return _tool_error(
                "invalid_arguments",
                "run_shell timeout_s must be greater than 0 and at most 86400",
                "provide a finite positive timeout",
            )

        cwd = Path(raw_cwd)
        if not cwd.is_absolute():
            cwd = self.project_dir / cwd
        cwd = cwd.resolve(strict=False)
        if os.name == "nt":
            shell_argv = [
                "powershell.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ]
        else:
            shell_argv = [os.environ.get("SHELL") or "/bin/sh", "-lc", command]
        env = os.environ.copy()
        env.update(raw_env)
        result = await self._setup_runner.run(RunConfig(
            command=shell_argv,
            cwd=str(cwd),
            timeout_s=float(timeout_s),
            env=env,
        ))

        def bounded(value: str, limit: int = 20_000) -> str:
            if len(value) <= limit:
                return value
            half = limit // 2
            return value[:half] + "\n...[output truncated]...\n" + value[-half:]

        return redact_sensitive_text(json.dumps({
            "command": command,
            "cwd": str(cwd),
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "wall_time_s": round(result.wall_time_s, 6),
            "stdout": bounded(result.stdout),
            "stderr": bounded(result.stderr),
        }, ensure_ascii=False))

    def _render_session_proposal(self, detector: SessionContract) -> str:
        """Render the executable contract itself instead of an LLM paraphrase."""
        import json

        measurement = detector.plan.measurement_plan
        validation = detector.plan.validation_plan
        constraints = normalize_constraints((
            *self.constraints,
            *detector.constraints,
        ))

        def command_lines(title: str, commands) -> list[str]:
            lines = [f"{title}:"]
            if not commands:
                return [*lines, "  (none)"]
            for index, command in enumerate(commands, 1):
                lines.append(
                    f"  {index}. "
                    + json.dumps(
                        command.as_dict(), ensure_ascii=False, sort_keys=True
                    )
                )
            return lines

        lines = [
            "SESSION_PROPOSAL",
            f"Title: {detector.title or '(automatic from objective)'}",
            f"Target: {detector.plan.target}",
            f"Project label: {detector.plan.metadata.get('project_type', 'unspecified')}",
            f"Display category: {detector.mode.value}",
            f"Goal: {detector.goal.value}",
            (
                f"Session scope: this session performs only the {detector.goal.value} "
                "objective. Repair and optimization are separate sessions."
            ),
            f"Objective: {detector.objective}",
            f"Workload: {detector.workload or '(none)' }",
            f"Modifiable roots: {', '.join(detector.modifiable_roots)}",
            f"Metric: {measurement.description}",
            f"Reset before each sample: {', '.join(measurement.reset_paths) or '(none)'}",
            "Preserved between samples: all state not listed in reset paths",
            *command_lines("Untimed preparation", measurement.prepare_commands),
            *command_lines("Timed commands", measurement.timed_commands),
            *command_lines(
                "Metric probe",
                (measurement.metric_command,) if measurement.metric_command else (),
            ),
            *command_lines(
                "Correctness output probe",
                (measurement.output_command,) if measurement.output_command else (),
            ),
            (
                "Correctness output input: "
                + (measurement.output_command_input or "(none)")
            ),
            (
                (
                    "Repair baseline completion assertions: "
                    if detector.goal is SessionGoal.REPAIR
                    else "Timed completion assertions: "
                )
                + measurement.completion_assertions.assertion_summary()
            ),
            (
                "Fresh output paths: "
                + (", ".join(measurement.fresh_output_paths) or "(none)")
            ),
            *command_lines("Observation commands", measurement.observation_commands),
            (
                "Repeat policy: harness selects and locks the count after the baseline "
                f"pilot (contract suggestion: {measurement.suggested_repeats or 'none'})"
            ),
            "Validation steps:",
        ]
        if validation.steps:
            for index, step in enumerate(validation.steps, 1):
                lines.extend((
                    f"  {index}. Purpose: {step.purpose}",
                    "     Command: "
                    + json.dumps(
                        step.command.as_dict(), ensure_ascii=False, sort_keys=True
                    ),
                    f"     Assertions: {step.assertion_summary()}; "
                    f"{'required' if step.required else 'optional'}",
                ))
        else:
            lines.append("  (none beyond exact baseline output equivalence)")
        lines.extend((
            f"Constraints: {'; '.join(constraints) or '(none)'}",
            f"Build inputs: {', '.join(detector.plan.build_inputs) or '(none)'}",
            f"Expected artifacts: {', '.join(detector.plan.artifacts) or '(none)'}",
            f"Measurement evidence: {'; '.join(measurement.evidence) or '(none)'}",
            f"Comment: {detector.rationale or '(none)'}",
            "Preflight starts automatically for this contract.",
        ))
        return "\n".join(lines)

    def _contract_context_messages(self) -> list[dict]:
        """Compact contract evidence while preserving the complete transcript."""
        import json

        system = str(self.messages[0]["content"]).split(
            "\n\n--- PROJECT INVENTORY ---", 1
        )[0]
        user_inputs = [
            str(message.get("content") or "")
            for message in self.messages
            if message.get("role") == "user"
        ]

        calls: dict[str, tuple[str, object]] = {}
        for message in self.messages:
            for call in message.get("tool_calls", []) or []:
                function = call.get("function", {})
                calls[str(call.get("id", ""))] = (
                    str(function.get("name", "unknown")),
                    function.get("arguments", {}),
                )

        evidence_entries: list[str] = []
        for message in self.messages:
            if message.get("role") != "tool":
                continue
            name, arguments = calls.get(
                str(message.get("tool_call_id", "")), ("unknown", {})
            )
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            result = str(message.get("content") or "")
            compact_result = (
                result
                if len(result) <= 4_000
                else result[:2_000] + "\n...[result compacted]...\n" + result[-2_000:]
            )
            evidence_entries.append(
                f"TOOL {name} {json.dumps(arguments, ensure_ascii=True)}\n"
                f"RESULT\n{compact_result}"
            )

        evidence: list[str] = []
        evidence_size = 0
        evidence_budget = 32_000
        for entry in reversed(evidence_entries):
            if evidence_size + len(entry) > evidence_budget:
                continue
            evidence.append(entry)
            evidence_size += len(entry)
        evidence.reverse()

        recovery = bool(self._preflight_failures or self._contract_failures)
        instruction = (
            (
                "This is a preflight recovery for a contract failure. Treat the exact failure feedback below "
                "as a binding test failure for the previous contract. First audit the "
                "previous contract and change the failing field or command; do not "
                "resubmit the same structure with new prose. Use the available tools, "
                "including run_contract_command for exact argv checks, then submit a "
                "corrected SessionContract. Use run_shell only for host-shell "
                "exploration. If repository and runner evidence cannot resolve a "
                "material choice, ask the user rather than submitting another guess."
            )
            if recovery
            else (
                "Continue gathering material evidence with the available tools. "
                "Submit the SessionContract when its objective, executable workflow, "
                "correctness evidence, and modifiable boundary are supported. Request "
                "counts are audit metadata and never force contract submission."
            )
        )
        failure_context = ""
        if recovery:
            failures = [
                *(f"preflight: {failure}" for failure in self._preflight_failures),
                *(f"contract submission: {failure}" for failure in self._contract_failures),
            ]
            failure_context = (
                "\n\nPREFLIGHT FAILURE FEEDBACK (must be repaired)\n"
                + "\n".join(
                    f"{index}. {failure}"
                    for index, failure in enumerate(failures, 1)
                )
                + "\nBefore submitting, verify all of the following: commands that produce "
                "timed inputs are in measurement.prepare_commands; every artifact is a "
                "literal path (no wildcard); and reset/measurement `.eleos` paths refer "
                "to the same project-root storage even when command cwd differs. Keep "
                "all measurement fields nested under measurement. Repair contracts "
                "must prove stage completion with completion_assertions and/or "
                "fresh_output_paths without deleting external output."
            )
        compact = (
            "Construct the final SessionContract from the following init context. "
            + instruction
            + "\n\n"
            "USER AND HARNESS INSTRUCTIONS\n"
            + "\n\n".join(user_inputs)
            + "\n\nGATHERED TOOL EVIDENCE\n"
            + ("\n\n".join(evidence) or "(no tool evidence)")
            + failure_context
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": compact},
        ]

    async def _complete(self) -> SetupReply:
        """Continue init until a contract is submitted or user input is required."""
        import json

        recovery_mode = bool(self._preflight_failures or self._contract_failures)
        contract_context_messages: list[dict] | None = (
            self._contract_context_messages()
            if recovery_mode else None
        )

        def record(message: dict, *, live_message: dict | None = None) -> None:
            self._append_setup_message(message, live_message=live_message)
            if contract_context_messages is not None:
                contract_context_messages.append(copy.deepcopy(live_message or message))

        def apply_queued_user_input() -> bool:
            items = self.user_input.drain()
            for item in items:
                record({
                    "role": "user",
                    "content": f"User-provided session context:\n{item}",
                })
            return bool(items)

        while True:
            apply_queued_user_input()
            active_tools = self._tools if self._pending_detector is None else []
            active_tool_names = {
                tool["function"]["name"] for tool in active_tools
            }
            self._llm_request_sequence += 1
            request_sequence = self._llm_request_sequence
            phase = "contract recovery" if recovery_mode else "contract discovery"
            self._emit_progress(SetupProgress(
                kind="llm_request",
                request_sequence=request_sequence,
                phase=phase,
            ))
            started_at = time.monotonic()
            api_messages, context_stats = bound_api_messages(
                copy.deepcopy(contract_context_messages or self.messages)
            )
            try:
                response = await self.client.complete(
                    model=self.model,
                    messages=api_messages,
                    tools=active_tools,
                    temperature=0.2,
                    drop_params=True,
                    reasoning_effort=self.reasoning_effort,
                )
            except Exception as error:
                self._emit_progress(SetupProgress(
                    kind="provider_paused",
                    request_sequence=request_sequence,
                    phase=phase,
                    result_chars=int(getattr(error, "attempts", 1)),
                    result_preview=redact_sensitive_text(str(error))[:1000],
                ))
                return SetupReply(
                    text=(
                        "The LLM request failed and init is paused without losing its "
                        "conversation; enter any message to retry."
                    )
                )
            self._emit_progress(SetupProgress(
                kind="llm_response",
                request_sequence=request_sequence,
                phase=phase,
                elapsed_s=time.monotonic() - started_at,
                tool_count=len(response.tool_calls or []),
                usage=response.usage,
                cache_hit=response.cache_hit,
            ))

            text = response.content or ""
            tool_calls = response.tool_calls or []

            if not tool_calls:
                record({"role": "assistant", "content": text})
                if apply_queued_user_input():
                    self._pending_detector = None
                    self._state = SetupState.COLLECTING
                    continue
                if "SESSION_PROPOSAL" in text:
                    if self._pending_detector is None:
                        correction = (
                            "SESSION_PROPOSAL was ignored because no complete contract "
                            "was submitted. Inspect the project and call "
                            "submit_session_contract first."
                        )
                        record({"role": "user", "content": correction})
                        continue
                    self._state = SetupState.AWAITING_PREFLIGHT
                    text = self._render_session_proposal(self._pending_detector)
                    return SetupReply(text=text, cache_hit=response.cache_hit)
                if "READY" in text:
                    correction = (
                        "READY is not an init control signal. Submit a contract and "
                        "present SESSION_PROPOSAL; the harness runs preflight "
                        "automatically."
                    )
                    record({"role": "user", "content": correction})
                    continue
                if self._pending_detector is not None:
                    record({
                        "role": "user",
                        "content": (
                            "A contract is already accepted, but the response did not "
                            "present SESSION_PROPOSAL. Do not call tools or revise the "
                            "contract. Present the exact accepted proposal now."
                        ),
                    })
                    continue
                return SetupReply(text=text, cache_hit=response.cache_hit)

            # Tool calls present — execute them and continue the loop
            record({
                "role": "assistant",
                "content": text or None,
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": (
                                json.dumps(tc["arguments"])
                                if isinstance(tc["arguments"], dict)
                                else tc["arguments"]
                            ),
                        },
                    }
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                arguments = tc.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                tool_name = (
                    "submit_session_contract"
                    if tc["name"] == "submit_session_detector"
                    else tc["name"]
                )
                if tool_name not in active_tool_names:
                    result = _tool_error(
                        "tool_unavailable",
                        f"{tc['name']} is not available in the current init phase",
                        "use a currently advertised tool",
                    )
                else:
                    self._emit_progress(SetupProgress(
                        kind="tool_call",
                        request_sequence=request_sequence,
                        phase=phase,
                        tool_name=tc["name"],
                        arguments=arguments,
                    ))
                    result = await self._execute_tool_async(tool_name, arguments)
                self._emit_progress(SetupProgress(
                    kind="tool_result",
                    request_sequence=request_sequence,
                    phase=phase,
                    tool_name=tc["name"],
                    result_chars=len(result),
                    result_preview=_setup_tool_result_preview(tc["name"], result),
                ))
                live_result = _compact_progress_text(result, 8_000)
                record({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }, live_message={
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": live_result,
                })

                if (
                    tool_name == "submit_session_contract"
                    and self._pending_detector is not None
                ):
                    if apply_queued_user_input():
                        self._pending_detector = None
                        self._state = SetupState.COLLECTING
                        record({
                            "role": "user",
                            "content": (
                                "The contract was submitted before the latest user "
                                "input was available. Reconsider it and submit a new "
                                "contract if appropriate."
                            ),
                        })
                        break
                    self._state = SetupState.AWAITING_PREFLIGHT
                    return SetupReply(
                        text=self._render_session_proposal(self._pending_detector),
                        cache_hit=response.cache_hit,
                    )

                if (
                    tool_name == "submit_session_contract"
                    and self._pending_detector is None
                ):
                    failure = redact_sensitive_text(result)
                    if self._contract_failures and self._contract_failures[-1] == failure:
                        self._state = SetupState.COLLECTING
                        return SetupReply(
                            text=(
                                "Contract construction is blocked by an unchanged "
                                "submission failure. Provide additional information or "
                                "correct the unresolved assumption. Latest error: "
                                + failure
                            )
                        )
                    self._contract_failures.append(failure)
                    recovery_mode = True
                    contract_context_messages = self._contract_context_messages()
                    record({
                        "role": "user",
                        "content": (
                            "The submitted contract was rejected. Use the exact tool "
                            "feedback to correct its executable content. Continue "
                            "investigating or verifying commands as needed; do not "
                            "resubmit the unchanged payload."
                        ),
                    })

    async def _run_detector_preflight(
        self,
        *,
        text: str,
        cache_hit: bool,
        detector: SessionContract,
        constraints: tuple[str, ...],
    ) -> SetupReply:
        preflight_started_at = time.monotonic()
        self._emit_progress(SetupProgress(
            kind="preflight_start",
            request_sequence=self._llm_request_sequence,
            phase="preflight",
        ))
        try:
            report = await asyncio.to_thread(self.inventory.describe, detector.plan)
            if detector.goal is SessionGoal.OPTIMIZE:
                parse_objective(detector.objective)
            evidence = await self._preflight_detector(
                report,
                modifiable_roots=detector.modifiable_roots,
            )
            if not isinstance(evidence, PreflightEvidence):
                # Test doubles and older embedders may validate without returning
                # reusable evidence. The Agent will run its own baseline in that case.
                evidence = None
        except ValueError as error:
            self._emit_progress(SetupProgress(
                kind="preflight_error",
                request_sequence=self._llm_request_sequence,
                phase="preflight",
                elapsed_s=time.monotonic() - preflight_started_at,
            ))
            failure = redact_sensitive_text(str(error))
            repeated = failure in self._preflight_failures
            self._preflight_failures.append(failure)
            self._preflight_recovery_pending = not repeated
            if self._preflight_recovery_pending:
                next_action = (
                    "Inspect the failure with read-only tools, submit a corrected "
                    "contract, and present a new SESSION_PROPOSAL. Preflight will run "
                    "automatically again."
                )
            else:
                next_action = (
                    "Automatic preflight recovery paused because the same failure "
                    "recurred without new evidence. Report the exact blocker and wait "
                    "for additional user information instead of repeating unchanged work."
                )
            correction = f"The contract failed preflight: {failure}. {next_action}"
            self._pending_detector = None
            self._state = SetupState.COLLECTING
            self._append_setup_message({"role": "user", "content": correction})
            return SetupReply(text=correction, cache_hit=cache_hit)
        self._emit_progress(SetupProgress(
            kind="preflight_complete",
            request_sequence=self._llm_request_sequence,
            phase="preflight",
            elapsed_s=time.monotonic() - preflight_started_at,
        ))
        accepted_contract = replace(
            detector,
            constraints=constraints,
        )
        config = EngineConfig(
            project_dir=self.project_dir,
            target=detector.plan.target,
            workload=detector.workload,
            objective=detector.objective,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            plan_overrides=self.plan_overrides,
            optimization_mode=detector.mode,
            constraints=constraints,
            setup_transcript=self.transcript(),
            session_contract=accepted_contract,
            execution_plan=report.plan,
            preflight_evidence=evidence,
        )
        self._state = SetupState.READY
        return SetupReply(text=text, config=config, cache_hit=cache_hit)

    async def _probe_changed_input_preparation(
        self,
        report,
        runtime: ProjectRuntime,
        modifiable_roots: tuple[str, ...],
    ):
        """Prove preparation still works when declared editable inputs are stale."""
        plan = report.plan
        if (
            not plan.measurement_plan.prepare_commands
            or not plan.build_inputs
        ):
            return None

        root = report.project_root.resolve()
        roots = tuple(
            root if item == "." else (root / item).resolve(strict=False)
            for item in modifiable_roots
        )
        paths: list[Path] = []
        for item in plan.build_inputs:
            path = (root / item).resolve(strict=False)
            if (
                path.is_file()
                and not path.is_symlink()
                and any(path == allowed or allowed in path.parents for allowed in roots)
            ):
                paths.append(path)
        paths = list(dict.fromkeys(paths))
        if not paths:
            return None

        snapshots: list[tuple[Path, int, int]] = []
        restore_errors: list[str] = []
        probe_time_ns = time.time_ns() + 1_000_000_000
        result = None
        probe_error: Exception | None = None
        try:
            for path in paths:
                stat = path.stat()
                snapshots.append((path, stat.st_atime_ns, stat.st_mtime_ns))
                os.utime(
                    path,
                    ns=(stat.st_atime_ns, max(probe_time_ns, stat.st_mtime_ns + 1)),
                )
            result = await runtime.run_preparation()
        except Exception as error:
            probe_error = error
        finally:
            for path, access_ns, modified_ns in reversed(snapshots):
                try:
                    os.utime(path, ns=(access_ns, modified_ns))
                except OSError as error:
                    restore_errors.append(
                        f"{path.relative_to(root)}: {type(error).__name__}: {error}"
                    )
        if restore_errors:
            raise ValueError(
                "preflight could not restore build-input timestamps after the "
                f"preparation probe: {'; '.join(restore_errors)}"
            )
        if probe_error is not None:
            raise ValueError(
                "preparation rebuild probe raised "
                f"{type(probe_error).__name__}: {probe_error}"
            ) from probe_error
        assert result is not None
        if result.exit_code != 0 or result.timed_out:
            diagnostic = (result.execution_log or result.stderr)[-4000:]
            touched = ", ".join(str(path.relative_to(root)) for path in paths)
            raise ValueError(
                "preparation cannot rebuild after declared modifiable build inputs "
                f"became stale (phase=preparation; inputs={touched}); provide a "
                "preparation command with its complete execution environment: "
                f"{diagnostic}"
            )
        return result

    async def _preflight_detector(
        self,
        report,
        *,
        modifiable_roots: tuple[str, ...] = (".",),
    ) -> PreflightEvidence:
        """Prove the accepted commands once before Agent receives the contract."""
        runtime = ProjectRuntime(report)
        runtime.cache.enabled = False
        repair_goal = report.plan.metadata.get("session_goal") == "repair"
        preparation_probe = await self._probe_changed_input_preparation(
            report,
            runtime,
            modifiable_roots,
        )
        try:
            measurement = await runtime.run(repeat=1)
        except Exception as error:
            raise ValueError(f"measurement command raised {type(error).__name__}: {error}") from error
        if preparation_probe is not None:
            measurement = replace(
                measurement,
                execution_log=(
                    preparation_probe.execution_log + measurement.execution_log
                ),
            )
        if repair_goal:
            if measurement.timed_out:
                raise ValueError(
                    "repair reproducer timed out instead of producing a bounded failure"
                )
            if "[repair evidence probe failed]" in measurement.stderr:
                raise ValueError(
                    "repair reproducer failed, but its declared metric/output evidence "
                    f"could not be collected: {measurement.stderr[-3000:]}"
                )
            if measurement.exit_code == 0:
                raise ValueError(
                    "repair reproducer exited successfully; the declared command does "
                    "not reproduce the requested failure"
                )
            if measurement.failure_phase != "timed":
                raise ValueError(
                    "repair preflight failed before the declared reproducer could "
                    f"establish the target failure (phase={measurement.failure_phase or 'unknown'}): "
                    f"{measurement.stderr[-3000:]}"
                )
            workload_cost_s = (
                measurement.external_wall_time_s
                if measurement.external_wall_time_s is not None
                else measurement.wall_time_s
            )
            if workload_cost_s < 30.0:
                repeated = await runtime.run(repeat=1)
                if (
                    repeated.exit_code == 0
                    or repeated.timed_out
                    or "[repair evidence probe failed]" in repeated.stderr
                    or repeated.stdout != measurement.stdout
                    or repeated.failure_phase != "timed"
                ):
                    raise ValueError(
                        "repair baseline did not reproduce the same failure with stable "
                        "correctness output"
                    )
            return PreflightEvidence(
                measurement=measurement,
                validation_count=0,
                expected_failure=True,
            )
        if measurement.exit_code != 0 or measurement.timed_out:
            diagnostic = (measurement.stdout + measurement.stderr)[-4000:]
            raise ValueError(
                f"measurement failed with exit {measurement.exit_code}: "
                f"{diagnostic}"
            )
        workload_cost_s = (
            measurement.external_wall_time_s
            if measurement.external_wall_time_s is not None
            else measurement.wall_time_s
        )
        if workload_cost_s < 30.0:
            repeated = await runtime.run(repeat=2)
            if (
                repeated.exit_code != 0
                or repeated.timed_out
                or not repeated.outputs_consistent
                or repeated.stdout != measurement.stdout
            ):
                raise ValueError(
                    "measurement output is not deterministic across identical runs. "
                    "Eleos measures time externally; print only a stable correctness "
                    "summary and never print elapsed durations or timestamps"
                )
        results = await runtime.run_tests()
        for step, (_, result) in zip(report.plan.validation_plan.steps, results):
            if step.required and (result.exit_code != 0 or result.timed_out):
                raise ValueError(
                    f"required validation '{step.purpose}' failed with exit "
                    f"{result.exit_code}: {result.stderr[-2000:]}"
                )
        return PreflightEvidence(
            measurement=measurement,
            validation_count=len(results),
        )

    @staticmethod
    def _parse_ready(
        text: str,
    ) -> tuple[
        str,
        OptimizationMode,
        str | None,
        str,
        tuple[str, ...],
    ] | None:
        if "READY:" not in text:
            return None
        values: dict[str, str] = {}
        constraints: list[str] = []
        for line in text.rsplit("READY:", 1)[1].strip().splitlines():
            key, separator, value = line.partition(":")
            normalized_key = key.strip()
            if (
                separator
                and normalized_key == "constraint"
                and value.strip()
                and value.strip().lower() not in {"none", "null", "n/a"}
            ):
                constraints.append(value.strip())
            elif separator and normalized_key in {
                "target", "mode", "workload", "objective"
            }:
                values[normalized_key] = value.strip()
        if not values.get("target") or not values.get("objective"):
            return None
        workload = values.get("workload")
        if not workload or workload.lower() in {"none", "null", "n/a"}:
            workload = None
        try:
            mode = OptimizationMode(values.get("mode", "runtime").lower())
        except ValueError:
            return None
        return (
            values["target"],
            mode,
            workload,
            values["objective"],
            normalize_constraints(constraints),
        )
