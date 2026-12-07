"""Structured session transcript recording and human-readable export."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from eleos.core.session_artifacts import SessionArtifacts


def _preview(value: Any, limit: int = 420) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) <= limit:
        return text
    return text[:limit // 2] + "\n…\n" + text[-limit // 2:]


def _prompt_delta(previous: list[dict], messages: list[dict]) -> list[str]:
    prefix = 0
    for old, new in zip(previous, messages):
        if old != new:
            break
        prefix += 1
    # After window eviction, many messages remain unchanged beyond the common prefix.
    def signature(message: dict) -> str:
        return json.dumps(message, ensure_ascii=False, sort_keys=True)

    remaining = Counter(signature(message) for message in previous[prefix:])
    added = []
    for message in messages[prefix:]:
        key = signature(message)
        if remaining[key]:
            remaining[key] -= 1
        else:
            added.append(message)
    lines = [
        f"Messages in prompt: {len(messages)} · unchanged prefix {prefix} · "
        f"added {len(added)} · removed {sum(remaining.values())}."
    ]
    for message in added:
        role = message.get("role", "unknown")
        if role == "tool":
            lines.append(f"- Tool input from `{message.get('name', '?')}` "
                         f"({len(message.get('content') or '')} characters).")
        elif role == "assistant":
            names = [call.get("function", {}).get("name", "?") for call in message.get("tool_calls") or ()]
            lines.append("- Prior assistant response" + (f" ({', '.join(names)})." if names else "."))
        else:
            preview = _preview(message.get("content", ""), 1400)
            lines.extend(("", f"**{role}**", "", "> " + preview.replace("\n", "\n> ")))
    return lines


class TranscriptRecorder:
    """Record the optimization conversation and render it as Markdown."""

    def __init__(self, artifacts: SessionArtifacts) -> None:
        self.artifacts = artifacts
        self.path = artifacts.ensure_stream("transcript.jsonl")

    def record(self, event_type: str, payload: dict[str, Any]) -> None:
        self.artifacts.append_jsonl(
            "transcript.jsonl",
            {"type": event_type, **payload},
        )

    def write_markdown(self, metadata: dict[str, Any] | None = None) -> Path:
        content = self._render_document(
            self._event_lines(self.path),
            session_id=self.artifacts.session_id,
            metadata=metadata,
        )
        return self.artifacts.write_text("conversation.md", content)

    @staticmethod
    def _render_document(
        events: Iterable[tuple[int, dict[str, Any]]],
        *,
        session_id: str,
        metadata: dict[str, Any] | None = None,
        source_name: str = "transcript.jsonl",
    ) -> str:
        lines = [
            "# Eleos Optimization Conversation",
            "",
            f"- Session: `{session_id}`",
            f"- Source: [transcript.jsonl](<{source_name}>)",
            "- Requests show input changes, model responses and tool previews. "
            "Line numbers locate full events in the source.",
            "",
        ]
        if metadata:
            lines.extend(("## Session Context", "", "```json"))
            lines.append(json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True))
            lines.extend(("```", ""))

        previous: list[dict] = []
        hypothesis = None
        for line_no, event in events:
            event_type = str(event.get("type", "event"))
            request_id = event.get("request_id") or event.get("pass_id")
            if event_type == "checkpoint":
                hypothesis = event.get("hypothesis_sequence")
                continue
            if event_type in {"llm_request_start", "llm_pass_start"}:
                if event.get("state") == "branch" and event.get("request_sequence") == 1 and hypothesis:
                    lines.extend((f"## Hypothesis {hypothesis}", ""))
                lines.extend((f"### LLM Request `{request_id}`", ""))
                continue
            if event_type == "llm_request":
                messages = event.get("messages") or []
                lines.append(f"**Input** · {event.get('model', '')} · line {line_no}")
                lines.extend(_prompt_delta(previous, messages))
                previous = messages
            elif event_type == "llm_response":
                lines.append(f"**Response** · line {line_no}")
                if (event.get("content") or "").strip():
                    lines.extend(("", "> " + event["content"].strip().replace("\n", "\n> ")))
                for call in event.get("tool_calls") or ():
                    lines.append(f"- `{call.get('name', '?')}` {_preview(call.get('arguments', {}))}")
                usage = event.get("usage") or {}
                if usage:
                    lines.append(f"Tokens · input {usage.get('prompt_tokens', '?')} · "
                                 f"cached {usage.get('cached_prompt_tokens', 'unreported')} · "
                                 f"output {usage.get('completion_tokens', '?')}")
            elif event_type == "tool_interaction":
                preview = _preview(event.get("result", ""))
                lines.extend((f"Tool: `{event.get('name')}` · line {line_no}", "",
                              "> " + preview.replace("\n", "\n> ")))
            elif event_type == "branch_outcome":
                lines.extend((f"**Hypothesis {event.get('sequence')} · {event.get('status')}** "
                              f"· line {line_no}", "", str(event.get("description") or event.get("summary") or "")))
            elif event_type in {"llm_request_end", "llm_pass_end"}:
                if event.get("outcome") in {"complete", "tools_executed"}:
                    continue
                lines.append(f"**Request outcome** · line {line_no} · {_preview(event)}")
            elif event_type in {"session_resume", "session_start", "session_end", "user_intervention",
                                "direction_promoted", "observer_request", "observer_response", "setup", "setup_state"}:
                lines.extend((f"**{event_type}** · line {line_no}", "", _preview(
                    event.get("question") or event.get("text") or event, 1400)))
            elif event_type == "log" and event.get("role") in {"error", "user"}:
                lines.extend((f"**{event['role']}** · line {line_no}", "", _preview(event.get("text", ""))))
            else:
                continue
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _event_lines(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
        if not path.exists():
            return
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    yield line_no, value

    @staticmethod
    def _read_events_from(path: Path) -> list[dict[str, Any]]:
        return [event for _, event in TranscriptRecorder._event_lines(path)]



def render_transcript_file(
    source: Path,
    destination: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Render an existing JSONL transcript without creating a session artifact."""
    source = source.resolve()
    destination = destination or source.with_name("conversation.md")
    session_id = str((metadata or {}).get("session_id") or source.parent.name)
    try:
        source_name = Path(os.path.relpath(source, destination.parent)).as_posix()
    except ValueError:  # Windows paths on different drives.
        source_name = source.as_posix()
    events = TranscriptRecorder._event_lines(source)
    content = TranscriptRecorder._render_document(
        events,
        session_id=session_id,
        metadata=metadata,
        source_name=source_name,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination
