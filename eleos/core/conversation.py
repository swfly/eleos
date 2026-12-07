"""Multi-turn conversation management for the agentic optimizer.

Provides Message, ToolCall, and Conversation classes that maintain
full dialog history and support forking for branch isolation.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from copy import deepcopy
from dataclasses import dataclass
from typing import Any


_MAX_LIVE_TOOL_RESULT_CHARS = 40_000
_MAX_API_CONTEXT_CHARS = 450_000
_FOCUSED_HISTORY_CHARS = 320_000
_MAX_HANDOFF_EVIDENCE_CHARS = 64_000
_MAX_HANDOFF_ITEM_CHARS = 20_000
_BRANCH_HANDOFF = re.compile(
    r"^[ \t]*Finding:[ \t]*\S[^\r\n]{0,900}\r?\n[ \t]*Next check:[ \t]*\S[^\r\n]{0,600}\r?$",
    re.MULTILINE | re.IGNORECASE,
)
_MILESTONE_TOOLS = frozenset({"edit_file", "create_file", "run_target", "run_diagnostic"})
RUNTIME_CONTEXT_PREFIX = "User-provided runtime context:\n"
_COMPACTED_HISTORY_NOTICE = (
    "Harness compacted older completed interactions from the live provider context. "
    "Full evidence remains in the session transcript. Re-read current files and "
    "rerun focused tools before relying on omitted state."
)


@dataclass
class ToolCall:
    """A tool invocation requested by the assistant."""

    id: str
    name: str
    arguments: dict[str, Any]

    @staticmethod
    def generate_id() -> str:
        return f"call_{uuid.uuid4().hex[:12]}"


@dataclass
class Message:
    """A single message in a conversation thread.

    Supports all OpenAI-compatible roles:
    - system: initial instructions
    - user: human or observation input
    - assistant: LLM response (may include tool_calls)
    - tool: result of a tool execution
    """

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    cache_control: dict[str, str] | None = None  # e.g. {"type": "ephemeral"} for Anthropic

    def to_api_dict(self) -> dict[str, Any]:
        """Convert to the dict format expected by litellm/OpenAI."""
        msg: dict[str, Any] = {"role": self.role}

        if self.content is not None:
            msg["content"] = self.content

        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": _serialize_arguments(tc.arguments),
                    },
                }
                for tc in self.tool_calls
            ]
            # OpenAI requires content to be present (can be null)
            if "content" not in msg:
                msg["content"] = None

        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id

        if self.name is not None:
            msg["name"] = self.name

        if self.cache_control is not None:
            msg["cache_control"] = self.cache_control

        return msg


class Conversation:
    """A thread of messages that accumulates over time.

    Supports forking for branch isolation — a branch gets a copy of
    the trunk history and diverges independently.
    """

    def __init__(self, messages: list[Message] | None = None) -> None:
        self.messages: list[Message] = messages or []
        self.last_api_compaction: dict[str, int] = {}
        self._retained_tool_evidence: list[tuple[str, str]] = []

    def add_system(self, content: str, cache: bool = False) -> None:
        """Add a system message."""
        cache_control = {"type": "ephemeral"} if cache else None
        self.messages.append(Message(role="system", content=content, cache_control=cache_control))

    def add_user(self, content: str, cache: bool = False) -> None:
        """Add a user message (human input or observation)."""
        cache_control = {"type": "ephemeral"} if cache else None
        self.messages.append(Message(role="user", content=content, cache_control=cache_control))

    def add_assistant(self, content: str | None = None, tool_calls: list[ToolCall] | None = None) -> None:
        """Add an assistant message (LLM response)."""
        self.messages.append(Message(role="assistant", content=content, tool_calls=tool_calls))

    def add_tool_result(self, call_id: str, name: str, content: str) -> str:
        """Add bounded live evidence; durable transcripts retain the full result."""
        summary = _execution_summary(name, content) if len(content) > _MAX_LIVE_TOOL_RESULT_CHARS else ""
        prefix = f"Execution fields: {summary}\n" if summary else ""
        bounded = prefix + _compact_text(
            content,
            _MAX_LIVE_TOOL_RESULT_CHARS - len(prefix),
            reason=(
                "tool result compacted for live context; rerun a narrower search/read "
                "for omitted evidence"
            ),
        )
        self.messages.append(
            Message(
                role="tool",
                content=bounded,
                tool_call_id=call_id,
                name=name,
            )
        )
        return bounded

    def fork(self, context: str) -> "Conversation":
        """Create a branch conversation with additional context.

        The branch gets a deep copy of all current messages plus
        an extra user message with the branch-specific context.
        Marks the last trunk message as a cache breakpoint so all
        branches share the cached prefix.
        """
        branch = Conversation(messages=deepcopy(self.messages))
        branch._retained_tool_evidence = deepcopy(self._retained_tool_evidence)
        if branch.messages:
            branch.messages[-1].cache_control = {"type": "ephemeral"}
        branch.add_user(context)
        return branch

    def compact(self, summary: str) -> None:
        """Replace phase-local history with a short, authoritative summary.

        Full requests, responses, and tool results remain in the session transcript.
        The live conversation only needs system constraints plus the evidence that the
        next phase must retain.
        """
        durable_messages = [
            deepcopy(message) for message in self.messages
            if message.role == "system" or (
                message.role == "user" and (message.content or "").startswith(RUNTIME_CONTEXT_PREFIX)
            )
        ]
        self.messages = durable_messages
        self._retained_tool_evidence = []
        self.add_user(summary, cache=True)

    def compact_with_tool_evidence(
        self,
        summary: str,
        *,
        tool_names: frozenset[str],
        max_evidence_chars: int = _MAX_HANDOFF_EVIDENCE_CHARS,
        carry_refs: set[str] | None = None,
    ) -> dict[str, int]:
        """Compact a phase while retaining bounded, exact tool observations.

        Tool exchanges are rendered as ordinary harness evidence rather than fake
        provider tool calls. Newest unique calls win, which keeps the observations
        that directly preceded phase synthesis while avoiding repeated reads.
        """
        if max_evidence_chars < 1_000:
            raise ValueError("handoff evidence budget must be at least 1000 characters")

        calls: dict[str, ToolCall] = {}
        new_entries: list[tuple[str, str]] = []
        for message in self.messages:
            if message.role == "assistant" and message.tool_calls:
                for call in message.tool_calls:
                    calls[call.id] = call
                continue
            if message.role != "tool" or message.tool_call_id is None:
                continue
            call = calls.get(message.tool_call_id)
            if call is None or call.name not in tool_names:
                continue
            signature = json.dumps(
                {"tool": call.name, "arguments": call.arguments},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            key = hashlib.sha256(signature.encode("utf-8")).hexdigest()
            result = message.content or "(empty result)"
            block = f"### {signature}\n{result}"
            new_entries.append((key, block))

        prior = self._retained_tool_evidence
        prior_count = len(prior)
        if carry_refs is not None:
            prior = [(key, block) for key, block in prior if f"E-{key[:12]}" in carry_refs]
        entries = [*prior, *new_entries]
        selected_reversed: list[tuple[str, str]] = []
        seen: set[str] = set()
        retained_chars = 0
        duplicate_count = 0
        for key, block in reversed(entries):
            if key in seen:
                duplicate_count += 1
                continue
            seen.add(key)
            separator_chars = 2 if selected_reversed else 0
            remaining = max_evidence_chars - retained_chars - separator_chars
            if remaining < 1_000:
                break
            label_chars = len(f"[E-{key[:12]}]\n")
            bounded = _compact_text(
                block,
                min(_MAX_HANDOFF_ITEM_CHARS, remaining - label_chars),
                reason="older detail omitted from cross-phase working evidence",
            )
            selected_reversed.append((key, bounded))
            retained_chars += separator_chars + label_chars + len(bounded)

        selected = list(reversed(selected_reversed))
        handoff = summary.rstrip()
        if selected:
            handoff += (
                "\n\n## Retained Working Evidence\n\n"
                "These are exact, bounded results from the completed investigation. "
                "Use them as the current working set. Do not repeat an identical "
                "discovery call unless required detail was omitted or the relevant "
                "source state has changed.\n\n"
                + "\n\n".join(f"[E-{key[:12]}]\n{block}" for key, block in selected)
            )
        self.compact(handoff)
        self._retained_tool_evidence = selected
        return {
            "prior_interactions": prior_count,
            "available_interactions": len(new_entries),
            "retained_interactions": len(selected),
            "duplicate_interactions": duplicate_count,
            "dropped_interactions": max(
                0, prior_count + len(new_entries) - duplicate_count - len(selected)
            ),
            "evidence_chars": retained_chars,
        }

    def retained_tool_evidence(self) -> list[dict[str, str]]:
        """Serialize bounded cross-phase evidence for a safe-boundary checkpoint."""
        return [
            {"key": key, "content": content}
            for key, content in self._retained_tool_evidence
        ]

    def observed_read_paths(self, start: int) -> set[str]:
        """Return paths whose file read actually produced source in this planning pass."""
        paths = {}
        observed = set()
        for message in self.messages[start:]:
            for call in message.tool_calls or ():
                if call.name == "read_file" and isinstance(call.arguments.get("path"), str):
                    paths[call.id] = call.arguments["path"]
            if message.role == "tool" and message.tool_call_id in paths:
                content = message.content or ""
                if content and not content.startswith(("Error:", "(offset ")):
                    observed.add(paths[message.tool_call_id])
        return observed

    def restore_retained_tool_evidence(self, values: object) -> None:
        """Restore validated evidence metadata from a session checkpoint."""
        if values is None:
            self._retained_tool_evidence = []
            return
        if not isinstance(values, list):
            raise ValueError("checkpoint tool evidence is invalid")
        restored: list[tuple[str, str]] = []
        total_chars = 0
        for value in values:
            if not isinstance(value, dict):
                raise ValueError("checkpoint tool evidence contains an invalid item")
            key = value.get("key")
            content = value.get("content")
            if (
                not isinstance(key, str)
                or len(key) != 64
                or not isinstance(content, str)
            ):
                raise ValueError("checkpoint tool evidence contains invalid fields")
            total_chars += len(content) + (2 if restored else 0)
            if total_chars > _MAX_HANDOFF_EVIDENCE_CHARS:
                raise ValueError("checkpoint tool evidence exceeds the handoff limit")
            restored.append((key, content))
        self._retained_tool_evidence = restored

    def recall_tool_result(
        self, query: str = "", result_index: int | None = None, offset: int = 0,
    ) -> str:
        """Find or page previously observed branch evidence without rerunning a tool."""
        if not isinstance(query, str) or type(offset) is not int or offset < 0:
            return "Error: [invalid_arguments] Use a text query and a non-negative integer offset."
        if result_index is not None and (type(result_index) is not int or result_index < 0):
            return "Error: [invalid_arguments] Use a result_index returned by the search."
        calls: dict[str, ToolCall] = {}
        matches = []
        needle = query.casefold()
        for index, message in enumerate(self.messages):
            for call in message.tool_calls or ():
                calls[call.id] = call
            if message.role != "tool" or message.name == "recall_tool_result":
                continue
            call = calls.get(message.tool_call_id or "")
            if call is None:
                continue
            if result_index is not None and result_index != index:
                continue
            result = message.content or ""
            arguments = json.dumps(call.arguments, ensure_ascii=False)
            if result_index is not None:
                entry = f"{call.name} {arguments}\n{result}"
                end = offset + 3_000
                return json.dumps({
                    "result_index": index, "text": entry[offset:end],
                    "next_offset": end if end < len(entry) else None,
                }, ensure_ascii=False)
            if needle in f"{call.name} {arguments}\n{result}".casefold():
                matches.append({
                    "result_index": index, "tool": call.name,
                    "arguments_preview": arguments[:160], "result_preview": result[:160],
                })
        if result_index is not None:
            return "Error: [unknown_result] Search this branch for a result_index."
        matches.reverse()
        return json.dumps({
            "matches": matches[offset:offset + 8],
            "next_offset": offset + 8 if offset + 8 < len(matches) else None,
        }, ensure_ascii=False)

    def to_api_messages(
        self,
        *,
        focused_branch: bool = False,
        branch_status: str = "",
        trailing_status: str = "",
        focused_limit: int = _FOCUSED_HISTORY_CHARS,
    ) -> list[dict[str, Any]]:
        """Convert to a bounded request while preserving recent usable evidence."""
        messages = [msg.to_api_dict() for msg in self.messages]
        messages, self.last_api_compaction = bound_api_messages(
            messages,
            worker_window=True,
            focused_branch=focused_branch,
            branch_status=branch_status,
            trailing_status=trailing_status,
            focused_limit=focused_limit,
        )
        return messages

    @property
    def last_assistant_content(self) -> str | None:
        """Get the content of the last assistant message."""
        for msg in reversed(self.messages):
            if msg.role == "assistant" and msg.content:
                return msg.content
        return None

    def __len__(self) -> int:
        return len(self.messages)

    def as_list(self) -> list[dict[str, Any]]:
        """Serialize the authoritative live conversation for a checkpoint."""
        return [message.to_api_dict() for message in self.messages]

    @classmethod
    def from_list(cls, values: list[dict[str, Any]]) -> "Conversation":
        """Restore a conversation previously produced by :meth:`as_list`."""
        messages: list[Message] = []
        for value in values:
            if not isinstance(value, dict) or not isinstance(value.get("role"), str):
                raise ValueError("checkpoint conversation contains an invalid message")
            tool_calls: list[ToolCall] | None = None
            raw_calls = value.get("tool_calls")
            if raw_calls:
                tool_calls = []
                for raw_call in raw_calls:
                    function = raw_call.get("function", {})
                    arguments = function.get("arguments", "{}")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    tool_calls.append(ToolCall(
                        id=str(raw_call["id"]),
                        name=str(function["name"]),
                        arguments=dict(arguments),
                    ))
            messages.append(Message(
                role=value["role"],
                content=value.get("content"),
                tool_calls=tool_calls,
                tool_call_id=value.get("tool_call_id"),
                name=value.get("name"),
                cache_control=value.get("cache_control"),
            ))
        return cls(messages)


def _serialize_arguments(args: dict[str, Any]) -> str:
    """Serialize tool call arguments to JSON string."""
    return json.dumps(args)


def _compact_text(value: str, limit: int, *, reason: str) -> str:
    if len(value) <= limit:
        return value
    marker = f"\n...[{len(value) - limit} characters omitted: {reason}]...\n"
    head = min(200, max(0, limit - len(marker)))
    tail = max(0, limit - len(marker) - head)
    return value[:head] + marker + (value[-tail:] if tail else "")


def _execution_summary(name: str, content: str) -> str:
    """Extract decision evidence while the complete execution result is available."""
    if name not in {"run_shell", "run_target", "run_diagnostic"}:
        return ""
    if content.startswith("Execution fields: "):
        return content.partition("\n")[0].removeprefix("Execution fields: ")[:600]
    try:
        data = json.loads(content)
    except ValueError:
        return ""
    if not isinstance(data, dict):
        return ""
    fields = {k: data[k] for k in ("verification_passed", "exit_code", "failure_phase", "timed_out")
              if data.get(k) is not None}
    if data.get("verification_passed") is True:
        fields["wall_time_s"] = data.get("wall_time_s")
    if data.get("stderr"):
        fields["stderr_tail"] = str(data["stderr"])[-200:]
    if isinstance(data.get("probe"), dict):
        steps = [data["probe"], *data.get("steps", [])]
        failed = next((step for step in steps if step.get("status") == "failed"), None)
        fields["probe"] = data["probe"].get("status")
        fields["skipped"] = sum(step.get("status") == "skipped" for step in steps)
        if failed:
            fields["failed_step"] = str(failed.get("label", ""))[:100]
            fields["failures"] = str(failed.get("failures", []))[:200]
    return json.dumps(fields, ensure_ascii=False) if fields else ""


def bound_api_messages(
    source: list[dict[str, Any]],
    max_chars: int = _MAX_API_CONTEXT_CHARS,
    *,
    worker_window: bool = False,
    focused_branch: bool = False,
    branch_status: str = "",
    trailing_status: str = "",
    focused_limit: int = _FOCUSED_HISTORY_CHARS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Bound live context by dropping old complete interactions atomically.

    The authoritative conversation and transcript remain unchanged. Tool arguments
    are never rewritten: doing so would turn history compaction into fake tool calls
    that a model could copy. Assistant tool calls and their results are retained or
    omitted as one group so every returned request remains structurally valid.
    """
    import json

    messages = deepcopy(source)

    def rendered_chars(values: list[dict[str, Any]]) -> int:
        return len(json.dumps(values, ensure_ascii=False, separators=(",", ":")))

    original_chars = rendered_chars(messages)
    stats = {
        "original_chars": original_chars,
        "final_chars": original_chars,
        # Retained for transcript compatibility with earlier sessions.
        "tool_results": 0,
        "tool_arguments": 0,
        "assistant_messages": 0,
        "dropped_messages": 0,
        "dropped_groups": 0,
    }
    milestone = None
    if focused_branch:
        for message in reversed(messages):
            calls = message.get("tool_calls") or []
            if (
                message.get("role") == "assistant"
                and calls
                and any((call.get("function") or {}).get("name") in _MILESTONE_TOOLS for call in calls)
                and _BRANCH_HANDOFF.search(message.get("content") or "")
            ):
                milestone = message
                break
    always_trailing = (
        [{"role": "user", "content": trailing_status}]
        if trailing_status
        else []
    )
    soft_limit = min(max_chars, focused_limit) if focused_branch else max_chars
    uncompacted = messages + always_trailing if always_trailing else messages
    uncompacted_chars = rendered_chars(uncompacted) if always_trailing else original_chars
    if milestone is None and uncompacted_chars <= soft_limit:
        stats["final_chars"] = uncompacted_chars
        return uncompacted, stats

    anchor_indexes: set[int] = set()
    interaction_started = False
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "system":
            anchor_indexes.add(index)
        elif role == "user" and (
            not interaction_started or str(message.get("content", "")).startswith(RUNTIME_CONTEXT_PREFIX)
        ):
            anchor_indexes.add(index)
        elif role in {"assistant", "tool"}:
            interaction_started = True

    anchors = [
        message for index, message in enumerate(messages)
        if index in anchor_indexes
    ]
    remaining = [
        message for index, message in enumerate(messages)
        if index not in anchor_indexes
    ]
    if focused_branch and milestone is None and uncompacted_chars <= max_chars and rendered_chars(remaining) <= focused_limit:
        stats["final_chars"] = uncompacted_chars
        return uncompacted, stats

    # Parse provider history into API-valid atomic groups. A malformed historical
    # tool exchange is omitted during compaction rather than propagated as an orphan.
    groups: list[list[dict[str, Any]]] = []
    invalid_groups = 0
    index = 0
    while index < len(remaining):
        message = remaining[index]
        calls = message.get("tool_calls") or []
        if message.get("role") == "assistant" and calls:
            group = [message]
            index += 1
            while index < len(remaining) and remaining[index].get("role") == "tool":
                group.append(remaining[index])
                index += 1
            expected_ids = {
                str(call.get("id")) for call in calls if call.get("id") is not None
            }
            result_ids = [
                str(result.get("tool_call_id"))
                for result in group[1:]
                if result.get("tool_call_id") is not None
            ]
            if (
                expected_ids
                and len(result_ids) == len(expected_ids)
                and len(set(result_ids)) == len(result_ids)
                and set(result_ids) == expected_ids
            ):
                groups.append(group)
            else:
                invalid_groups += 1
            continue
        if message.get("role") == "tool":
            invalid_groups += 1
            index += 1
            continue
        groups.append([message])
        index += 1

    notice = {"role": "user", "content": (
        "Earlier branch calls and their observed results are searchable with "
        "recall_tool_result(query=...). Retrieve an observation before repeating its experiment."
        if focused_branch else _COMPACTED_HISTORY_NOTICE
    )}
    base = anchors + [notice]
    compacted_trailing = (
        [{"role": "user", "content": branch_status}]
        if focused_branch and branch_status
        else []
    )
    trailing_messages = [*compacted_trailing, *always_trailing]
    base_chars = rendered_chars(base + trailing_messages)
    if base_chars > max_chars:
        if uncompacted_chars <= max_chars:
            stats["final_chars"] = uncompacted_chars
            return uncompacted, stats
        raise ValueError(
            "Permanent system and phase-anchor messages exceed the live provider "
            f"context limit ({base_chars} > {max_chars} characters)"
        )

    # Evict whole groups in chunks. Until the next chunk fills, new turns append
    # to the same provider prefix instead of invalidating its cache every turn.
    available = max_chars - base_chars
    # Each group follows an existing message, so its leading comma replaces
    # one of the two JSON list brackets.
    sizes = [rendered_chars(group) - 1 for group in groups]
    keep_from = len(groups) - 1
    if focused_branch and sizes:
        # A parallel batch plus the harness's follow-up can exceed the soft
        # window. Keep this exchange intact up to the ordinary provider ceiling.
        latest_exchange = next(
            (i for i in range(len(groups) - 1, -1, -1) if groups[i][0].get("tool_calls")),
            keep_from,
        )
        tail_chars = sum(sizes[latest_exchange:])
        if tail_chars <= available:
            keep_from = latest_exchange
        available = min(available, max(focused_limit, tail_chars))
    boundary = next((i for i, group in enumerate(groups) if group[0] is milestone), None)
    if boundary is None:
        milestone = None
    first = boundary or 0
    if first == 0 and sum(sizes) <= available and uncompacted_chars <= max_chars and not invalid_groups:
        stats["final_chars"] = uncompacted_chars
        return uncompacted, stats
    overflow = sum(sizes[first:]) - available
    if overflow > 0:
        chunk = max(1, available // 2 if (focused_branch or worker_window) else available // 4)
        discard = ((overflow + chunk - 1) // chunk) * chunk
        for size in sizes[first:]:
            if discard <= 0:
                break
            # Keep the newest complete interaction whenever it fits on its own.
            if first == keep_from and size <= available:
                break
            discard -= size
            first += 1
    retained_groups = groups[first:]
    if focused_branch and first:
        # Keep pointers to the last omitted execution, edit and observation so a
        # branch can recover them even when it no longer remembers a search term.
        positions = {id(message): i for i, message in enumerate(messages)}
        notes: dict[str, str] = {}
        worker_note = ""
        for group in reversed(groups[:first]):
            calls = {call["id"]: call["function"] for call in group[0].get("tool_calls", [])}
            if not worker_note and calls:
                worker_note = (group[0].get("content") or "").strip()[:600]
            for result in reversed(group[1:]):
                name = result.get("name", "")
                if name == "recall_tool_result":
                    continue
                category = "observation"
                if name in {"edit_file", "create_file"}:
                    category = "edit"
                elif name in {"run_target", "run_diagnostic", "run_shell"}:
                    category = name
                if category not in notes:
                    raw = result.get("content") or ""
                    preview = _execution_summary(name, raw) or " ".join(raw[:200].split())
                    locator = ""
                    if category == "edit":
                        try:
                            args = json.loads(calls[result["tool_call_id"]]["arguments"])
                            locator = str(args.get("path", ""))[:160] + " "
                        except (ValueError, TypeError, KeyError, AttributeError):
                            pass
                    notes[category] = f"{name} result_index={positions[id(result)]}: {locator}{preview}"
            if len(notes) == 5 and worker_note:
                break
        if milestone is not None:
            worker_note = ""
            if all(group[0] is not milestone for group in retained_groups):
                worker_note = _BRANCH_HANDOFF.search(milestone["content"]).group()
        if worker_note:
            notes["worker"] = "Worker's earlier assessment: " + worker_note
        if notes:
            notice["content"] += "\nEarlier results:\n" + "\n".join(notes.values())
    bounded = (
        base
        + [message for group in retained_groups for message in group]
        + trailing_messages
    )
    actual_chars = rendered_chars(bounded)
    if actual_chars > max_chars and focused_branch:
        notice["content"] = notice["content"].partition("\nEarlier results:")[0]
        actual_chars = rendered_chars(bounded)
    if actual_chars > max_chars:
        raise AssertionError(
            f"Live provider context compaction exceeded its limit: "
            f"{actual_chars} > {max_chars}"
        )

    stats.update({
        "final_chars": actual_chars,
        "dropped_messages": len(messages) - (len(bounded) - len(trailing_messages)) + 1,
        "dropped_groups": len(groups) - len(retained_groups) + invalid_groups,
        "milestone_handoff": int(boundary is not None and boundary > 0),
    })
    return bounded, stats
