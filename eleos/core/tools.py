"""Tool definitions and execution dispatch for the agentic optimizer.

Provides:
- TOOL_DEFINITIONS: OpenAI-compatible function schemas for litellm
- ToolExecutor: Dispatches tool calls to generic source, measurement, and verification
  services
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eleos.core.candidates import CandidateArtifact
from eleos.core.conversation import Conversation, ToolCall
from eleos.core.diagnostics import DiagnosticToolbox
from eleos.core.hypotheses import HypothesisLibrary, compact_attempt_summary, direction_scope
from eleos.core.session_artifacts import (
    SessionArtifacts,
    credential_like_env_values,
    redact_sensitive_text,
)
from eleos.core.source_manager import SourceManager
from eleos.projects.runtime import ProjectRuntime
from eleos.shell.runner import RunConfig, RunResult, Runner
from eleos.verifier.checker import Checker


_INLINE_DIAGNOSTIC_CHARS = 2_000
_INLINE_DIAGNOSTIC_HEAD_CHARS = 200

_DIAGNOSTIC_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "object",
            "properties": {
                "argv": {"type": "array", "items": {"type": "string"}},
                "cwd": {"type": "string", "description": "Project-relative directory"},
                "env": {"type": "object", "additionalProperties": {"type": "string"}},
                "stdin": {"type": "string"},
                "timeout_s": {"type": "number"},
                "label": {"type": "string"},
            },
            "required": ["argv"],
            "additionalProperties": False,
        },
        "assertions": {
            "type": "object",
            "properties": {
                key: {"type": "array", "items": {"type": "string"}}
                for key in ("stdout_contains", "stderr_contains", "stdout_regex", "stderr_regex")
            },
            "additionalProperties": False,
        },
        "fresh_output_paths": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["command"],
    "additionalProperties": False,
}


def _bounded_diagnostic(value: str, limit: int) -> str:
    """Keep startup context and the usually more useful failure tail."""
    if len(value) <= limit:
        return value
    marker = f"\n...[{len(value) - limit} characters omitted; read full log]...\n"
    head = min(_INLINE_DIAGNOSTIC_HEAD_CHARS, max(0, limit - len(marker)))
    tail = max(0, limit - len(marker) - head)
    return value[:head] + marker + (value[-tail:] if tail else "")


def _diagnostic_previews(stdout: str, stderr: str) -> tuple[str, str]:
    """Share one small inline budget, favoring stderr and output tails."""
    if not stdout:
        return "", _bounded_diagnostic(stderr, _INLINE_DIAGNOSTIC_CHARS)
    if not stderr:
        return _bounded_diagnostic(stdout, _INLINE_DIAGNOSTIC_CHARS), ""
    stderr_budget = 1_500
    return (
        _bounded_diagnostic(stdout, _INLINE_DIAGNOSTIC_CHARS - stderr_budget),
        _bounded_diagnostic(stderr, stderr_budget),
    )


# --- Tool Schemas (OpenAI function calling format) ---

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read file contents from a project-relative or absolute path with "
                "standard line pagination. Use search first, "
                "then offset/limit for large files. Offset is the number of lines to "
                "skip (0-based); returned lines retain their real 1-based line numbers. "
                "Always read the relevant range before editing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Project-relative or absolute read-only path",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Number of lines to skip (default: 0)",
                        "minimum": 0,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to return",
                        "minimum": 1,
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List a project-relative or absolute directory, or recursively map "
                "files like rg --files. "
                "Use recursive=true with a narrow path or glob pattern for large projects."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Project-relative or absolute directory path (default: '.')"
                        ),
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to filter (e.g., '*.py')",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Recursively list matching files (default: false)",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Search any accessible project-relative or absolute path recursively, "
                "like rg. A selective file_pattern is required for directories so repository-wide "
                "searches do not scan every generated or binary-adjacent file. Literal search "
                "is the safe default; set regex=true only for a valid regular expression. "
                "Returns matching lines as 'file:line_num: content'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Search pattern (text or regex)",
                    },
                    "path": {
                        "type": "string",
                        "description": "Limit search to this directory or file",
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": (
                            "Selective file-name glob for directory searches, for example '*.cpp', "
                            "'*.log', or 'CMakeLists.txt'. Unfiltered globs such as '*' "
                            "are rejected; issue separate searches for different file types."
                        ),
                    },
                    "regex": {
                        "type": "boolean",
                        "description": "Treat pattern as regex (default: false)",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace exact text in a file. Pass either (search, replace) for one "
                "replacement or edits=[{search, replace}, ...] to apply multiple "
                "non-overlapping replacements atomically in one call. Every search "
                "string must match the file content precisely (including whitespace "
                "and indentation). Use read_file first if unsure of exact content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File to edit (relative path)",
                    },
                    "search": {
                        "type": "string",
                        "description": "Exact text to find in the file (single-edit mode)",
                    },
                    "replace": {
                        "type": "string",
                        "description": "Text to replace it with (single-edit mode)",
                    },
                    "edits": {
                        "type": "array",
                        "description": "Ordered list of {search, replace} edits applied atomically to path",
                        "items": {
                            "type": "object",
                            "properties": {
                                "search": {"type": "string"},
                                "replace": {"type": "string"},
                            },
                            "required": ["search", "replace"],
                        },
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create a new file. Fails if the file already exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to create (relative)",
                    },
                    "content": {
                        "type": "string",
                        "description": "File content",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "revert_edits",
            "description": (
                "Safely roll back all uncommitted Eleos edit_file/create_file changes back to "
                "the last mechanically accepted checkpoint without touching unrelated or "
                "pre-existing repository files."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run an arbitrary command in the host shell with the harness user's "
                "permissions. Use it during an active branch to build, execute, "
                "inspect, debug, and compose platform tools that do not fit the fixed "
                "target contract. Relative cwd values are rooted at the project; "
                "absolute cwd values may point anywhere accessible. Full output is "
                "persisted in the session and a bounded tail-oriented preview is "
                "returned. This is development evidence only and never verifies a "
                "candidate. Keep source edits transactional by using edit_file or "
                "create_file rather than shell text-rewrite commands."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Command text interpreted by the host shell",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Absolute path or path relative to the project root",
                    },
                    "env": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Environment overrides merged with the host",
                    },
                    "stdin": {
                        "type": "string",
                        "description": "Optional text piped verbatim to the shell process",
                    },
                    "timeout_s": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 86400,
                    },
                    "output_encoding": {
                        "type": "string",
                        "description": "Optional known redirected-output encoding",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_diagnostic",
            "description": (
                "Discover or execute platform diagnostic tools without affecting "
                "candidate verification. action=list returns the current platform "
                "inventory and diagnostic artifact directory; action=inspect returns "
                "one tool's capabilities; action=run executes the named tool with an "
                "argv tail and no implicit shell. Set observe_target=true only when "
                "the diagnostic process must already be running while one exact "
                "session target sample executes. action=experiment runs a checked probe "
                "and starts ordered steps only while the current checks pass. "
                "For experiments, top-level cwd and timeout_s default each command; "
                "individual commands can override them. Put output checks on the probe or step. "
                "Diagnostic results are evidence only; "
                "only run_target can accept a candidate. Direct generated dumps/traces "
                "to the diagnostic directory returned by action=list so the session "
                "manifest can track them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "inspect", "run", "experiment"],
                    },
                    "probe": _DIAGNOSTIC_STEP_SCHEMA,
                    "steps": {"type": "array", "items": _DIAGNOSTIC_STEP_SCHEMA},
                    "tool": {
                        "type": "string",
                        "description": (
                            "Inventory name for inspect/run, or an absolute executable "
                            "path for run"
                        ),
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Argument vector tail for action=run",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Absolute or project-relative working directory",
                    },
                    "env": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Environment overrides merged with the host",
                    },
                    "stdin": {"type": "string"},
                    "timeout_s": {
                        "type": "number",
                        "minimum": 1,
                        "maximum": 7200,
                    },
                    "output_encoding": {
                        "type": "string",
                        "description": "Optional known redirected-output encoding",
                    },
                    "observe_target": {
                        "type": "boolean",
                        "description": (
                            "Start the diagnostic command, then execute one exact "
                            "session target sample concurrently"
                        ),
                    },
                    "startup_delay_s": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 30,
                    },
                    "post_target_grace_s": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 60,
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_target",
            "description": (
                "Verify the current source candidate with the init-confirmed measurement "
                "plan. In an optimization session this promotes a diagnostic branch's "
                "current edits to a candidate for formal verification. The timed "
                "region, optional numeric metric probe, and untimed output probe are "
                "declared by that plan. Phase-labelled command output is returned as a "
                "bounded execution preview and persisted at full_output.execution. "
                "Returns exit_code, wall_time_s (the accepted "
                "metric sample), external_wall_time_s, stdout (truncated), stderr (truncated), "
                "and whether stdout matches the baseline. The harness chooses and locks "
                "the repeat count from the baseline pilot; the model cannot override it."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "profile_target",
            "description": (
                "Run the init-confirmed observation workflow. It may return structured "
                "hotspots from a static fallback adapter or raw diagnostics from the "
                "model-authored session contract. The harness-selected repeat policy cannot be "
                "changed through this tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "integer",
                        "description": "Number of hotspots to return (default: 10)",
                    },
                },
                "additionalProperties": False,
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_hypotheses",
            "description": (
                "Find prior experiments when the supplied history leaves an open question. "
                "Returns scopes, outcome summaries and timings. Use inspect_hypothesis "
                "for a selected experiment's complete direction and evidence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Terms to find in hypothesis directions and outcomes",
                    },
                    "status": {
                        "type": "string",
                        "enum": [
                            "proposed", "running", "accepted", "falsified",
                            "diagnosed", "inconclusive", "blocked",
                            "rejected_by_user",
                        ],
                        "description": "Optional outcome filter",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "description": "Maximum records to return (default: 10)",
                    },
                    "include_other_sessions": {
                        "type": "boolean",
                        "description": (
                            "Include records from earlier sessions (default: false; "
                            "searches the current session only unless true)"
                        ),
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_hypothesis",
            "description": (
                "Inspect one hypothesis-library record by ID, including its full direction, "
                "status, timing, and outcome evidence. Use view=edits to list archived "
                "file/edit indices, then edit_index for the exact historical edit (including "
                "rolled-back instrumentation). Follow next_offset for large edits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "hypothesis_id": {
                        "type": "string",
                        "description": "Full ID or current-session sequence as a string, e.g. '#94'",
                    },
                    "view": {"type": "string", "enum": ["details", "edits"]},
                    "edit_index": {"type": "integer", "minimum": 0},
                    "offset": {"type": "integer", "minimum": 0, "description": "Character offset in an archived edit"},
                },
                "required": ["hypothesis_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_tool_result",
            "description": (
                "Search this branch's previous tool arguments and observed result previews by "
                "literal substring. Open a match by result_index. Follow next_offset to page "
                "search results or historical text. Historical observations may predate edits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "result_index": {"type": "integer", "minimum": 0},
                    "offset": {"type": "integer", "minimum": 0},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_candidate",
            "description": (
                "Inspect a verified optimization candidate by ID. Returns its full "
                "ordered edits, unified diff, and benchmark evidence. Available only "
                "during consolidation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {
                        "type": "string",
                        "description": "Candidate ID from the integration summary",
                    },
                },
                "required": ["candidate_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_candidate",
            "description": (
                "Mechanically replay a verified candidate's complete ordered edit list. "
                "Fails atomically if its edits conflict with the current source. Run the "
                "target again after applying. Available only during consolidation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {
                        "type": "string",
                        "description": "Candidate ID from the integration summary",
                    },
                },
                "required": ["candidate_id"],
            },
        },
    },
]

# Tool sets for different states
STRATEGIZE_TOOLS = {
    "read_file", "list_files", "search", "profile_target", "run_diagnostic",
    "search_hypotheses", "inspect_hypothesis",
}
BRANCH_TOOLS = {
    "read_file", "list_files", "search", "edit_file", "create_file",
    "run_shell", "run_target", "profile_target", "run_diagnostic",
    "inspect_hypothesis", "search_hypotheses", "recall_tool_result",
}
CONSOLIDATE_TOOLS = {
    "read_file", "list_files", "search", "edit_file", "create_file",
    "run_shell", "run_target", "profile_target", "inspect_candidate", "apply_candidate",
}
FLEXIBLE_TOOLS = {
    "read_file", "list_files", "search", "edit_file", "create_file", "revert_edits",
    "run_shell", "run_target", "profile_target", "run_diagnostic", "recall_tool_result",
}


def get_tools_for_state(state: str) -> list[dict[str, Any]]:
    """Return tool definitions filtered for the given state."""
    allowed: set[str]
    if state == "strategize":
        allowed = STRATEGIZE_TOOLS
    elif state == "branch":
        allowed = BRANCH_TOOLS
    elif state == "consolidate":
        allowed = CONSOLIDATE_TOOLS
    elif state == "flexible":
        allowed = FLEXIBLE_TOOLS
    else:
        allowed = set()

    return [t for t in TOOL_DEFINITIONS if t["function"]["name"] in allowed]


_REQUIRED_TOOL_ARGS: dict[str, tuple[str, ...]] = {
    "read_file": ("path",),
    "search": ("pattern",),
    "edit_file": ("path",),
    "create_file": ("path", "content"),
    "inspect_hypothesis": ("hypothesis_id",),
    "inspect_candidate": ("candidate_id",),
    "apply_candidate": ("candidate_id",),
    "run_shell": ("command",),
    "run_diagnostic": ("action",),
}


def _tool_error(
    error_type: str,
    message: str,
    next_action: str,
    *,
    retryable: bool = True,
) -> str:
    """Return a compact, machine-readable error for the next LLM request.

    The ``Error:`` prefix is kept for compatibility with existing callers while
    the bracketed type and explicit next action distinguish bad tool input from
    a target/build failure.
    """
    return (
        f"Error: [{error_type}] {message} "
        f"Next action: {next_action} (retryable={'yes' if retryable else 'no'})"
    )


_DESTRUCTIVE_SHELL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bgit\b[^\r\n;|&]*\breset\b[^\r\n;|&]*--hard\b", "git reset --hard"),
    (r"\bgit\b[^\r\n;|&]*\bcheckout\b[^\r\n;|&]*\s--\s", "git checkout --"),
    (r"\bgit\b[^\r\n;|&]*\brestore\b(?![^\r\n;|&]*--staged\b)", "git restore"),
    (r"\bgit\b[^\r\n;|&]*\bclean\b[^\r\n;|&]*-[a-zA-Z]*[fx]", "git clean"),
    (r"\bgit\b[^\r\n;|&]*\bstash\b[^\r\n;|&]*\b(?:drop|clear)\b", "git stash drop/clear"),
    (r"\brm\b[^\r\n;|&]*-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(?:/|\.(?:/|\s|$)|\.git\b)", "rm -rf on root or repo"),
    (r"\bremove-item\b[^\r\n;|&]*-recurse[^\r\n;|&]*-force[^\r\n;|&]*(?:\.git\b|\s\.(?:\s|$|\\|/))", "Remove-Item -Recurse -Force on repo"),
)


def _destructive_shell_reason(command: str) -> str | None:
    """Block irreversible repository/history wiping commands in run_shell."""
    import re
    for pattern, label in _DESTRUCTIVE_SHELL_PATTERNS:
        if re.search(pattern, command, flags=re.IGNORECASE):
            return label
    return None


def _validate_tool_args(name: str, args: Any, *, project_dir: Path | None = None) -> str | None:
    if not isinstance(args, dict):
        return _tool_error(
            "invalid_arguments",
            f"{name} arguments must be an object, got {type(args).__name__}.",
            "send a JSON object matching the tool schema",
        )
    for key in _REQUIRED_TOOL_ARGS.get(name, ()):
        if key not in args:
            if name == "search" and "query" in args:
                return _tool_error("missing_argument", "Source search requires pattern.",
                                   "use search_hypotheses(query=...) for earlier attempts, or search(pattern=...) for source")
            return _tool_error(
                "missing_argument",
                f"{name} requires argument '{key}'.",
                f"read the tool schema and resend {name} with '{key}'",
            )

    string_args = {
        "read_file": ("path",),
        "list_files": ("path", "pattern"),
        "search": ("pattern", "file_pattern"),
        "edit_file": ("path", "search", "replace"),
        "create_file": ("path", "content"),
        "search_hypotheses": ("query", "status"),
        "inspect_hypothesis": ("hypothesis_id",),
        "inspect_candidate": ("candidate_id",),
        "apply_candidate": ("candidate_id",),
        "run_shell": ("command", "cwd", "stdin", "output_encoding"),
        "run_diagnostic": ("action", "tool", "cwd", "stdin", "output_encoding"),
    }
    for key in string_args.get(name, ()):
        if key in args and not isinstance(args.get(key), str):
            return _tool_error(
                "invalid_argument_type",
                f"{name}.{key} must be a string.",
                f"resend {name} with a string value for '{key}'",
            )
    if name == "search" and "path" in args and not isinstance(args["path"], str):
        return _tool_error(
            "invalid_argument_type",
            "search.path must be a string.",
            "resend search with a string path",
        )
    if name == "search":
        file_pattern = args.get("file_pattern", "").strip()
        if file_pattern in {"", "*", "**", "*.*", "**/*"} and not (
            project_dir is not None and args.get("path") and (project_dir / Path(args["path"]).expanduser()).is_file()
        ):
            return _tool_error(
                "unfiltered_search" if "file_pattern" in args else "missing_argument",
                "Directory search requires a selective 'file_pattern'.",
                "resend search with a selective glob such as '*.cpp' or '*.log'",
            )
    if name == "search" and "regex" in args and not isinstance(args["regex"], bool):
        return _tool_error(
            "invalid_argument_type",
            "search.regex must be a boolean.",
            "resend search with regex=true or regex=false",
        )
    if name == "list_files" and "recursive" in args and not isinstance(
        args["recursive"], bool
    ):
        return _tool_error(
            "invalid_argument_type",
            "list_files.recursive must be a boolean.",
            "resend list_files with recursive=true or recursive=false",
        )
    for key in ("offset", "limit", "start_line", "end_line", "repeat", "top_n", "edit_index"):
        if key in args and (
            isinstance(args[key], bool) or not isinstance(args[key], int)
        ):
            return _tool_error(
                "invalid_argument_type",
                f"{name}.{key} must be an integer.",
                f"resend {name} with an integer value for '{key}'",
            )
    for key in ("limit", "repeat", "top_n"):
        if key in args and args[key] < 1:
            return _tool_error(
                "invalid_argument_value",
                f"{name}.{key} must be at least 1.",
                f"resend {name} with a positive '{key}'",
            )
    if "offset" in args and args["offset"] < 0:
        return _tool_error(
            "invalid_argument_value",
            f"{name}.offset must be at least 0.",
            f"resend {name} with a non-negative offset",
        )
    if name == "read_file" and (
        ("offset" in args or "limit" in args)
        and ("start_line" in args or "end_line" in args)
    ):
        return _tool_error(
            "conflicting_arguments",
            "read_file cannot mix offset/limit with legacy start_line/end_line.",
            "resend read_file using only offset and limit",
        )
    if name == "edit_file":
        has_batch = "edits" in args
        has_single = "search" in args or "replace" in args
        if has_batch and has_single:
            return _tool_error(
                "conflicting_arguments",
                "edit_file cannot mix 'edits' with 'search'/'replace'.",
                "resend edit_file with either 'edits' or ('search', 'replace')",
            )
        if has_batch:
            edits = args["edits"]
            if not isinstance(edits, list) or not edits:
                return _tool_error(
                    "invalid_argument_value",
                    "edit_file.edits must be a non-empty array of {search, replace} objects.",
                    "resend edit_file with a non-empty edits array",
                )
            for idx, item in enumerate(edits):
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("search"), str)
                    or not isinstance(item.get("replace"), str)
                ):
                    return _tool_error(
                        "invalid_argument_type",
                        f"edit_file.edits[{idx}] must have string 'search' and 'replace' fields.",
                        "resend edit_file with valid {search, replace} objects",
                    )
                if item["search"] == item["replace"]:
                    return _tool_error(
                        "no_op_edit",
                        f"edit_file.edits[{idx}] has identical search and replace.",
                        "provide a genuinely different replacement for every edit",
                        retryable=False,
                    )
        else:
            for key in ("search", "replace"):
                if key not in args:
                    return _tool_error(
                        "missing_argument",
                        f"edit_file requires '{key}' (or an 'edits' array).",
                        f"resend edit_file with '{key}' or an 'edits' array",
                    )
            if args["search"] == args["replace"]:
                return _tool_error(
                    "no_op_edit",
                    "search and replace are identical; this edit would make no change.",
                    "read_file again and provide a genuinely different replacement",
                    retryable=False,
                )
    if name == "run_shell":
        if not args["command"].strip():
            return _tool_error(
                "invalid_argument_value",
                "run_shell.command must not be empty.",
                "resend run_shell with a non-empty host-shell command",
            )
        if "cwd" in args and not args["cwd"].strip():
            return _tool_error(
                "invalid_argument_value",
                "run_shell.cwd must not be empty.",
                "omit cwd or provide an absolute or project-relative directory",
            )
        if "env" in args and (
            not isinstance(args["env"], dict)
            or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in args["env"].items()
            )
        ):
            return _tool_error(
                "invalid_argument_type",
                "run_shell.env must map string names to string values.",
                "resend env as a JSON object of string values",
            )
        if "timeout_s" in args and (
            isinstance(args["timeout_s"], bool)
            or not isinstance(args["timeout_s"], (int, float))
            or not 0 < float(args["timeout_s"]) <= 86400
        ):
            return _tool_error(
                "invalid_argument_value",
                "run_shell.timeout_s must be greater than 0 and at most 86400.",
                "resend run_shell with a finite positive timeout",
            )
    if name == "run_diagnostic":
        action = args["action"]
        if action not in {"list", "inspect", "run", "experiment"}:
            return _tool_error(
                "invalid_argument_value",
                "run_diagnostic.action must be list, inspect, run, or experiment.",
                "resend run_diagnostic with a supported action",
            )
        if action == "experiment":
            unknown = sorted(set(args) - {"action", "probe", "steps", "cwd", "timeout_s"})
            if unknown or "probe" not in args:
                reason = f"unexpected experiment fields: {', '.join(unknown)}" if unknown else "missing probe"
                return _tool_error("invalid_arguments", reason,
                    'use probe={"command":{"argv":[...]}, "assertions":{"stdout_contains":[...]}} '
                    "or probe.fresh_output_paths; put dependent commands in steps")
            if "timeout_s" in args and (
                isinstance(args["timeout_s"], bool) or not isinstance(args["timeout_s"], (int, float))
                or not 1 <= args["timeout_s"] <= 7200
            ):
                return _tool_error("invalid_arguments", "experiment timeout_s must be 1 to 7200 seconds",
                                   "set a per-command default or omit timeout_s")
        if action in {"inspect", "run"} and not args.get("tool"):
            return _tool_error(
                "missing_argument",
                f"run_diagnostic action={action} requires argument 'tool'.",
                "choose a tool from action=list and resend the request",
            )
        if "args" in args and (
            not isinstance(args["args"], list)
            or any(not isinstance(item, str) for item in args["args"])
        ):
            return _tool_error(
                "invalid_argument_type",
                "run_diagnostic.args must be an array of strings.",
                "resend the argv tail as a JSON string array",
            )
        if "env" in args and (
            not isinstance(args["env"], dict)
            or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in args["env"].items()
            )
        ):
            return _tool_error(
                "invalid_argument_type",
                "run_diagnostic.env must map string names to string values.",
                "resend env as a JSON object of string values",
            )
        if "observe_target" in args and not isinstance(args["observe_target"], bool):
            return _tool_error(
                "invalid_argument_type",
                "run_diagnostic.observe_target must be a boolean.",
                "resend observe_target=true or observe_target=false",
            )
        for key in ("timeout_s", "startup_delay_s", "post_target_grace_s"):
            if key in args and (
                isinstance(args[key], bool)
                or not isinstance(args[key], (int, float))
            ):
                return _tool_error(
                    "invalid_argument_type",
                    f"run_diagnostic.{key} must be numeric.",
                    f"resend run_diagnostic with a numeric '{key}'",
                )
    return None


class ToolExecutor:
    """Executes tool calls through generic harness services.

    Connects:
    - read_file, list_files, search, edit_file, create_file → SourceManager
    - run_target → ProjectRuntime + Checker (for correctness validation)
    - profile_target → ProjectRuntime
    """

    def __init__(
        self,
        source_manager: SourceManager,
        runtime: ProjectRuntime,
        checker: Checker,
        hypothesis_library: HypothesisLibrary | None = None,
        session_artifacts: SessionArtifacts | None = None,
        record_measurement: Callable[[dict], None] | None = None,
    ) -> None:
        self._sm = source_manager
        self._runtime = runtime
        self._checker = checker
        self._hypothesis_library = hypothesis_library
        self._session_artifacts = session_artifacts
        self._record_measurement = record_measurement
        self._last_observation: dict | None = None
        self._run_target_called = False
        self._last_run_valid: bool | None = None
        self._last_run_result: RunResult | None = None
        self._measurement_repeat = 1
        self._run_sequence = (
            session_artifacts.last_command_log_sequence("runs", "run")
            if session_artifacts else 0
        )
        self._shell_sequence = (
            session_artifacts.last_command_log_sequence("shell", "shell")
            if session_artifacts else 0
        )
        self._candidates: dict[str, CandidateArtifact] = {}
        self._diagnostic_toolbox: DiagnosticToolbox | None = None
        self._shell_runner = Runner()
        self._discovery_cache: dict[tuple[str, str], str] = {}
        self._discovery_cache_hits = 0
        self._discovery_cache_misses = 0
        self._discovery_generation = source_manager.discovery_generation

    @property
    def discovery_cache_stats(self) -> dict[str, int]:
        """Return live read-only discovery cache counters."""
        return {
            "hits": self._discovery_cache_hits,
            "misses": self._discovery_cache_misses,
            "entries": len(self._discovery_cache),
        }

    def _cached_discovery(self, name: str, args: dict, operation) -> str:
        if self._discovery_generation != self._sm.discovery_generation:
            self._invalidate_discovery_cache()
        key = (
            name,
            json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )
        cached = self._discovery_cache.get(key)
        if cached is not None:
            self._discovery_cache_hits += 1
            return cached
        self._discovery_cache_misses += 1
        result = operation()
        self._discovery_cache[key] = result
        return result

    def _invalidate_discovery_cache(self) -> None:
        self._discovery_cache.clear()
        self._discovery_generation = self._sm.discovery_generation

    def _diagnostics(self) -> DiagnosticToolbox:
        if self._diagnostic_toolbox is None:
            self._diagnostic_toolbox = DiagnosticToolbox(
                project_dir=self._sm.project_dir,
                runtime=self._runtime,
                session_artifacts=self._session_artifacts,
            )
        return self._diagnostic_toolbox

    def diagnostic_prompt_summary(self) -> str:
        """Return compact discovered capabilities for the cached system prompt."""
        return self._diagnostics().prompt_summary()

    def register_candidates(self, candidates: list[CandidateArtifact]) -> None:
        """Replace the candidates available to the current consolidation."""
        self._candidates = {candidate.candidate_id: candidate for candidate in candidates}

    def set_measurement_repeat(self, repeat: int) -> None:
        """Lock the repeat count selected by the harness baseline pilot."""
        if repeat < 1:
            raise ValueError("measurement repeat must be at least 1")
        self._measurement_repeat = repeat

    def _invalidate_verification(self) -> None:
        self._run_target_called = False
        self._last_run_valid = None
        self._last_run_result = None
        self._last_observation = None
        self._invalidate_discovery_cache()

    def _track_dynamic_input(self, path: str) -> None:
        register = getattr(self._runtime, "add_dynamic_input", None)
        if register is not None:
            register(path)

    async def execute(self, tool_call: ToolCall, *, conversation: Conversation | None = None) -> str:
        """Execute a tool call and return the result as a string."""
        name = tool_call.name
        args = tool_call.arguments

        validation_error = _validate_tool_args(name, args, project_dir=self._sm.project_dir)
        if validation_error:
            return validation_error

        try:
            if name == "recall_tool_result":
                if conversation is None:
                    return _tool_error("no_branch_history", "No active branch history.", "inspect a completed hypothesis")
                if args.keys() - {"query", "result_index", "offset"}:
                    return _tool_error("invalid_arguments", "Unknown recall argument.", "use query, result_index or offset")
                return conversation.recall_tool_result(**args)

            if name == "read_file":
                return self._cached_discovery(
                    name,
                    args,
                    lambda: self._sm.read_file(
                        path=args["path"],
                        offset=args.get("offset", 0),
                        limit=args.get("limit"),
                        start_line=args.get("start_line"),
                        end_line=args.get("end_line"),
                    ),
                )

            elif name == "list_files":
                return self._cached_discovery(
                    name,
                    args,
                    lambda: self._sm.list_files(
                        path=args.get("path", "."),
                        pattern=args.get("pattern"),
                        recursive=args.get("recursive", False),
                    ),
                )

            elif name == "search":
                return self._cached_discovery(
                    name,
                    args,
                    lambda: self._sm.search(
                        pattern=args["pattern"],
                        path=args.get("path"),
                        regex=args.get("regex", False),
                        file_pattern=args.get("file_pattern"),
                    ),
                )

            elif name == "search_hypotheses":
                if self._hypothesis_library is None:
                    return _tool_error(
                        "hypothesis_library_unavailable",
                        "The hypothesis library is not configured.",
                        "continue with current-session evidence",
                        retryable=False,
                    )
                include_other = bool(args.get("include_other_sessions", False))
                current_session = (
                    self._session_artifacts.session_id
                    if self._session_artifacts is not None and not include_other
                    else None
                )
                records = self._hypothesis_library.search(
                    query=args.get("query", ""),
                    status=args.get("status"),
                    limit=args.get("limit", 10),
                    session_id=current_session,
                )
                summaries = [{
                    "hypothesis_id": record.hypothesis_id,
                    "status": record.status,
                    "scope": record.scope or direction_scope(record.direction),
                    "summary": record.summary or compact_attempt_summary(
                        record.direction, record.description
                    ),
                    "blocked_reason": record.blocked_reason,
                    "blocker_fingerprint": record.blocker_fingerprint,
                    "candidate_time_s": record.candidate_time_s,
                    "speedup": record.speedup,
                    "session_id": record.session_id,
                    "sequence": record.sequence,
                } for record in records]
                return json.dumps(summaries, ensure_ascii=False, separators=(",", ":"))

            elif name == "inspect_hypothesis":
                if self._hypothesis_library is None:
                    return _tool_error(
                        "hypothesis_library_unavailable",
                        "The hypothesis library is not configured.",
                        "continue with current-session evidence",
                        retryable=False,
                    )
                hypothesis_id = args["hypothesis_id"]
                sequence = hypothesis_id.removeprefix("#")
                if sequence.isascii() and sequence.isdigit() and self._session_artifacts is not None:
                    hypothesis_id = f"{self._session_artifacts.session_id}-h{int(sequence):04d}"
                record = self._hypothesis_library.get(hypothesis_id)
                if record is None:
                    return _tool_error(
                        "unknown_hypothesis",
                        f"Unknown hypothesis ID '{args['hypothesis_id']}'.",
                        "use search_hypotheses to find a valid ID",
                    )
                view = args.get("view", "details")
                if view == "edits":
                    if args.get("offset", 0) and "edit_index" not in args:
                        return _tool_error("invalid_arguments", "offset requires edit_index", "select one listed edit")
                    return json.dumps(self._hypothesis_library.archived_edits(
                        record, args.get("edit_index"), args.get("offset", 0),
                    ), ensure_ascii=False)
                if view != "details" or "edit_index" in args or "offset" in args:
                    return _tool_error("invalid_arguments", "unexpected hypothesis view or pagination",
                                       "use view=edits to inspect archived edits")
                details = record.as_dict()
                details["measurements"] = self._hypothesis_library.measurements(record)
                details["artifacts"] = self._hypothesis_library.artifacts(record)
                return json.dumps(details, separators=(",", ":"), ensure_ascii=False)

            elif name == "edit_file":
                if "edits" in args:
                    batch = [
                        {
                            "path": args["path"],
                            "search": item["search"],
                            "replace": item["replace"],
                        }
                        for item in args["edits"]
                    ]
                    errors = self._sm.apply_edits(batch)
                    if not errors:
                        self._track_dynamic_input(args["path"])
                        self._invalidate_verification()
                        return "OK"
                    return "Error: " + " | ".join(errors)
                result = self._sm.apply_edit(
                    path=args["path"],
                    search=args["search"],
                    replace=args["replace"],
                )
                if result == "OK":
                    self._track_dynamic_input(args["path"])
                    self._invalidate_verification()
                return result

            elif name == "create_file":
                result = self._sm.create_file(
                    path=args["path"],
                    content=args["content"],
                )
                if result == "OK":
                    self._track_dynamic_input(args["path"])
                    self._invalidate_verification()
                return result

            elif name == "revert_edits":
                reverted = self._sm.revert_branch_changes()
                self._invalidate_verification()
                return json.dumps({
                    "status": "clean",
                    "reverted_files": reverted,
                    "message": (
                        f"Reverted {len(reverted)} uncommitted file(s) to the last accepted checkpoint."
                        if reverted
                        else "No uncommitted edits to revert; working tree is already at the last accepted checkpoint."
                    ),
                }, ensure_ascii=False)

            elif name == "inspect_candidate":
                candidate = self._candidates.get(args["candidate_id"])
                if candidate is None:
                    return _tool_error(
                        "unknown_candidate",
                        f"Unknown candidate ID '{args['candidate_id']}'.",
                        "use inspect_candidate with an ID from the candidate summary",
                    )
                return json.dumps(candidate.as_dict(), indent=2, ensure_ascii=False)

            elif name == "apply_candidate":
                candidate = self._candidates.get(args["candidate_id"])
                if candidate is None:
                    return _tool_error(
                        "unknown_candidate",
                        f"Unknown candidate ID '{args['candidate_id']}'.",
                        "use inspect_candidate with an ID from the candidate summary",
                    )
                errors = self._sm.apply_edits(list(candidate.edits))
                if errors:
                    return _tool_error(
                        "candidate_conflict",
                        "Candidate could not be applied atomically: " + " | ".join(errors),
                        "inspect the candidate and current files; do not retry unchanged edits",
                        retryable=False,
                    )
                for edit in candidate.edits:
                    self._track_dynamic_input(edit["path"])
                self._invalidate_verification()
                return f"OK: Applied candidate '{candidate.candidate_id}'"

            elif name == "run_target":
                if self._sm.branch_active and not self._sm.has_branch_changes():
                    return _tool_error(
                        "no_net_changes",
                        "run_target requires a net filesystem change in the active branch.",
                        "make a coherent source change, or finish the branch as ruled out",
                        retryable=False,
                    )
                try:
                    return await self._run_target()
                finally:
                    self._invalidate_discovery_cache()

            elif name == "run_shell":
                blocked = _destructive_shell_reason(args["command"])
                if blocked:
                    return _tool_error(
                        "destructive_shell_blocked",
                        f"Blocked irreversible shell command ({blocked}).",
                        "use revert_edits() to undo uncommitted Eleos edits safely without touching unrelated repository state",
                        retryable=False,
                    )
                try:
                    return await self._run_shell(
                        command=args["command"],
                        cwd=args.get("cwd"),
                        env=args.get("env"),
                        stdin=args.get("stdin"),
                        timeout_s=float(args.get("timeout_s", 300.0)),
                        output_encoding=args.get("output_encoding"),
                    )
                finally:
                    self._invalidate_discovery_cache()

            elif name == "run_diagnostic":
                diagnostics = self._diagnostics()
                action = args["action"]
                if action == "list":
                    return diagnostics.list()
                if action == "inspect":
                    return diagnostics.inspect(args["tool"])
                try:
                    if action == "experiment":
                        if not self._sm.branch_active:
                            return _tool_error(
                                "branch_required",
                                "Checked experiments run inside an active branch.",
                                "propose the experiment in the strategy direction",
                            )
                        try:
                            return await diagnostics.run_experiment(
                                args["probe"], args.get("steps", []),
                                cwd=args.get("cwd", "."), timeout_s=args.get("timeout_s", 300.0),
                            )
                        except ValueError as error:
                            return _tool_error(
                                "invalid_diagnostic_experiment", str(error),
                                "correct the experiment command or assertion",
                            )
                    return await diagnostics.run(
                        tool=args["tool"],
                        args=args.get("args", []),
                        cwd=args.get("cwd"),
                        env=args.get("env"),
                        stdin=args.get("stdin"),
                        timeout_s=args.get("timeout_s", 300.0),
                        output_encoding=args.get("output_encoding"),
                        observe_target=args.get("observe_target", False),
                        startup_delay_s=args.get("startup_delay_s", 1.0),
                        post_target_grace_s=args.get("post_target_grace_s", 3.0),
                    )
                finally:
                    self._invalidate_discovery_cache()

            elif name == "profile_target":
                try:
                    return await self._profile_target(
                        top_n=args.get("top_n", 10),
                    )
                finally:
                    self._invalidate_discovery_cache()

            else:
                return f"Error: Unknown tool '{name}'"

        except Exception as e:
            return _tool_error(
                "tool_execution",
                f"{name} failed unexpectedly: {e}",
                "inspect the error and adjust the call; do not repeat it unchanged",
            )

    async def _run_shell(
        self,
        *,
        command: str,
        cwd: str | None,
        env: dict[str, str] | None,
        stdin: str | None,
        timeout_s: float,
        output_encoding: str | None,
    ) -> str:
        """Run one unrestricted host-shell command as non-acceptance evidence."""
        raw_cwd = Path(cwd).expanduser() if cwd else self._sm.project_dir
        if not raw_cwd.is_absolute():
            raw_cwd = self._sm.project_dir / raw_cwd
        resolved_cwd = raw_cwd.resolve(strict=False)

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

        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        result = await self._shell_runner.run(RunConfig(
            command=shell_argv,
            cwd=str(resolved_cwd),
            env=merged_env,
            stdin=stdin,
            timeout_s=timeout_s,
            output_encoding=output_encoding,
        ))
        self._shell_sequence += 1

        stdout_preview, stderr_preview = _diagnostic_previews(
            result.stdout, result.stderr
        )
        sensitive_values = credential_like_env_values(env or {})
        execution = redact_sensitive_text(
            "\n".join((
                f"command={command}",
                f"cwd={resolved_cwd}",
                f"exit_code={result.exit_code}",
                f"timed_out={result.timed_out}",
                f"wall_time_s={result.wall_time_s:.6f}",
                "--- stdout ---",
                result.stdout,
                "--- stderr ---",
                result.stderr,
            )),
            sensitive_values,
        )
        output: dict[str, Any] = {
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "wall_time_s": round(result.wall_time_s, 6),
            "cwd": str(resolved_cwd),
            "acceptance_evidence": False,
            "verification_changed": False,
        }
        if stdout_preview:
            output["stdout"] = redact_sensitive_text(
                stdout_preview, sensitive_values
            )
        if stderr_preview:
            output["stderr"] = redact_sensitive_text(
                stderr_preview, sensitive_values
            )

        if self._session_artifacts is not None:
            full_output: dict[str, str] = {}
            for stream, content in (
                ("stdout", result.stdout),
                ("stderr", result.stderr),
                ("execution", execution),
            ):
                if not content:
                    continue
                path = self._session_artifacts.write_shell_log(
                    self._shell_sequence, stream, content
                )
                full_output[stream] = str(
                    path.relative_to(self._sm.project_dir)
                ).replace("\\", "/")
            if full_output:
                output["full_output"] = full_output

        return redact_sensitive_text(
            json.dumps(output, indent=2, ensure_ascii=False), sensitive_values
        )

    async def _run_target(
        self, repeat: int | None = None, *, variant: str = "candidate"
    ) -> str:
        """Run the target and return structured result."""
        self._run_target_called = True
        self._last_run_valid = None
        self._last_run_result = None
        self._last_observation = None
        self._run_sequence += 1
        effective_repeat = self._measurement_repeat if repeat is None else max(1, repeat)
        observation: dict[str, Any] = {
            "variant": variant, "repeat": effective_repeat, "error": None,
        }
        try:
            output = await self._verify_target(effective_repeat, observation)
        except asyncio.CancelledError:
            observation["error"] = "run_target cancelled"
            self._last_run_valid = False
            raise
        except Exception as error:
            observation["error"] = redact_sensitive_text(str(error))
            self._last_run_valid = False
            raise
        finally:
            result = self._last_run_result
            samples = []
            external_samples = []
            if result is not None:
                samples = list(result.all_times or [result.wall_time_s])
                external_samples = list(result.all_external_wall_times)
                if not external_samples and result.external_wall_time_s is not None:
                    external_samples.append(result.external_wall_time_s)
            observation.update({
                "valid": self._last_run_valid is True,
                "samples": samples,
                "external_wall_time_samples": external_samples,
                "exit_code": result.exit_code if result else None,
                "timed_out": result.timed_out if result else None,
                "failure_phase": result.failure_phase if result else None,
            })
            self._last_observation = observation
            if self._record_measurement is not None:
                self._record_measurement(observation)
        return output

    async def _verify_target(self, effective_repeat: int, observation: dict) -> str:
        result = await self._runtime.run(repeat=effective_repeat)
        self._last_run_result = result

        stdout_matches = None
        stdout_diff: str | None = None
        if self._checker.has_baseline:
            verify = self._checker.verify(result.stdout)
            stdout_matches = result.stdout == self._checker.baseline and verify.correct
            stdout_diff = verify.diff

        stdout_preview, stderr_preview = _diagnostic_previews(
            result.stdout, result.stderr
        )

        output: dict[str, Any] = {
            "exit_code": result.exit_code,
            "wall_time_s": round(result.wall_time_s, 6),
            "external_wall_time_s": (
                round(result.external_wall_time_s, 6)
                if result.external_wall_time_s is not None else None
            ),
            "stdout_matches_baseline": stdout_matches,
            "outputs_consistent": result.outputs_consistent,
            "completed_runs": result.completed_runs,
            "failure_phase": result.failure_phase,
            "configured_repeat": effective_repeat,
            "external_wall_time_samples": result.all_external_wall_times,
        }

        tests_passed: bool | None = None
        test_details: list[dict[str, Any]] = []
        declared_validation_steps = self._runtime.plan.validation_plan.steps
        validation_steps = tuple(
            step for step in declared_validation_steps if step.required
        )
        if result.exit_code == 0 and stdout_matches is not False and validation_steps:
            # Required checks protect candidate acceptance. Optional checks are
            # intentionally left for preflight or explicit diagnostic runs so a
            # broad suite cannot multiply the cost of every hypothesis.
            test_results = await self._runtime.run_tests(required_only=True)
            tests_passed = all(
                (not step.required)
                or (test.exit_code == 0 and not test.timed_out)
                for step, (_, test) in zip(validation_steps, test_results)
            )
            for step, (command, test) in zip(validation_steps, test_results):
                test_details.append({
                    "name": command.label,
                    "purpose": step.purpose,
                    "required": step.required,
                    "assertions": step.assertion_summary(),
                    "exit_code": test.exit_code,
                    "stderr": test.stderr[-1000:] if test.exit_code else "",
                })
            output["tests_passed"] = tests_passed
            output["tests"] = test_details
        optional_steps = [
            step.command.label
            for step in declared_validation_steps
            if not step.required
        ]
        if optional_steps:
            output["optional_tests_skipped"] = optional_steps

        self._last_run_valid = (
            result.exit_code == 0
            and stdout_matches is not False
            and result.outputs_consistent
            and tests_passed is not False
            and not result.timed_out
        )
        output["verification_passed"] = self._last_run_valid
        output["timed_out"] = result.timed_out
        observation.update({
            "stdout_matches_baseline": stdout_matches,
            "outputs_consistent": result.outputs_consistent,
            "tests_passed": tests_passed,
            "completed_runs": result.completed_runs,
        })
        output["measurement_usable"] = self._last_run_valid
        full_output: dict[str, str] = {}
        if self._session_artifacts is not None:
            streams: list[tuple[str, str]] = []
            if not self._last_run_valid:
                streams.extend((
                    ("stdout", result.stdout),
                    ("stderr", result.stderr),
                ))
            streams.append(("execution", result.execution_log))
            for stream, content in streams:
                if not content:
                    continue
                path = self._session_artifacts.write_run_log(
                    self._run_sequence, stream, content
                )
                full_output[stream] = str(
                    path.relative_to(self._sm.project_dir)
                ).replace("\\", "/")
        if full_output:
            output["full_output"] = full_output

        if not self._last_run_valid:
            output["measurement_rejected_reason"] = (
                "Correctness/consistency verification failed; ignore all timing values "
                "from this run and repair the current change before measuring again."
            )
            if result.execution_log:
                output["execution"] = _bounded_diagnostic(
                    result.execution_log, _INLINE_DIAGNOSTIC_CHARS
                )

        if result.all_times:
            output["runs"] = len(result.all_times)
            output["time_min_s"] = round(result.time_min, 6) if result.time_min is not None else None
            output["time_median_s"] = round(result.time_median, 6) if result.time_median is not None else None
            output["time_stdev_s"] = round(result.time_stdev, 6) if result.time_stdev is not None else None

        if result.exit_code != 0:
            if stdout_preview:
                output["stdout"] = stdout_preview
            if stderr_preview:
                output["stderr"] = stderr_preview
        if stdout_diff:
            output["output_diff"] = stdout_diff[:1500]

        return json.dumps(output, indent=2)

    async def _profile_target(
        self, top_n: int = 10, repeat: int | None = None
    ) -> str:
        """Profile the target and return hotspot data."""
        effective_repeat = self._measurement_repeat if repeat is None else max(1, repeat)
        profile, cache_hit = await self._runtime.profile(
            top_n=top_n, repeat=effective_repeat
        )

        if not profile.hotspots:
            return json.dumps({
                "total_time_s": round(profile.total_time_s, 6),
                "hotspots": [],
                "observation_source": profile.source,
                "diagnostic": profile.diagnostic,
                "cache_hit": cache_hit,
            })

        hotspots = []
        for h in profile.hotspots:
            hotspots.append({
                "function": h.function,
                "file": h.file,
                "line": h.line,
                "cumulative_time_s": round(h.cumulative_time_s, 6),
                "calls": h.calls,
            })

        result: dict[str, Any] = {
            "total_time_s": round(profile.total_time_s, 6),
            "hotspots": hotspots,
            "observation_source": profile.source,
            "diagnostic": profile.diagnostic,
            "cache_hit": cache_hit,
        }
        if effective_repeat > 1:
            result["runs"] = effective_repeat

        return json.dumps(result, indent=2)

def parse_tool_calls_from_response(response_message: Any) -> list[ToolCall]:
    """Parse tool calls from a litellm response message object.

    Handles the litellm/OpenAI response format and converts to our ToolCall dataclass.
    """
    if not hasattr(response_message, "tool_calls") or not response_message.tool_calls:
        return []

    calls: list[ToolCall] = []
    for tc in response_message.tool_calls:
        arguments = tc.function.arguments
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}

        calls.append(ToolCall(
            id=tc.id,
            name=tc.function.name,
            arguments=arguments,
        ))

    return calls
