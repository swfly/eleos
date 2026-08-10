"""Structured session transcript recording and human-readable export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eleos.core.session_artifacts import SessionArtifacts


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
        events = self._read_events()
        content = self._render_document(
            events,
            session_id=self.artifacts.session_id,
            metadata=metadata,
        )
        return self.artifacts.write_text("conversation.md", content)

    @staticmethod
    def _render_document(
        events: list[dict[str, Any]],
        *,
        session_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        lines = [
            "# Eleos Optimization Conversation",
            "",
            f"- Session: `{session_id}`",
            "- Source: `transcript.jsonl`",
            "- Contains LLM messages, tool interactions, system logs, and state "
            "transitions in chronological order.",
            "",
        ]
        if metadata:
            lines.extend(("## Session Context", "", "```json"))
            lines.append(json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True))
            lines.extend(("```", ""))

        event_index = 0
        active_request: str | None = None
        for event in events:
            event_type = str(event.get("type", "event"))
            timestamp = event.get("ts", "")
            # pass_id and llm_pass_* are accepted only for old session archives.
            request_id = event.get("request_id") or event.get("pass_id")
            if event_type in {"llm_request_start", "llm_pass_start"}:
                active_request = str(request_id or "unknown")
                request_sequence = event.get("request_sequence")
                sequence_text = (
                    f", sequence: `{request_sequence}`"
                    if request_sequence is not None else ""
                )
                lines.extend((
                    f"## LLM Request `{active_request}`",
                    "",
                    f"Phase: `{event.get('state', 'unknown')}`{sequence_text}",
                    "Prompt, response, and any requested tools are grouped below.",
                    "",
                ))
                continue
            if event_type in {"llm_request_end", "llm_pass_end"}:
                lines.extend((
                    f"### Request outcome: `{event.get('outcome', 'unknown')}`",
                    "",
                ))
                continue
            if request_id and str(request_id) == active_request:
                heading = {
                    "llm_request": "### Prompt sent to LLM",
                    "llm_response": "### Response from LLM",
                    "tool_interaction": "### Tool interaction requested by LLM",
                }.get(event_type, f"### {event_type}")
                lines.extend((f"{heading} `[{timestamp}]`", ""))
            else:
                event_index += 1
                lines.extend((f"## {event_index}. Harness event: {event_type} `[{timestamp}]`", ""))
            lines.extend(TranscriptRecorder._render_event(event))
            lines.append("")

        return "\n".join(lines)

    def _read_events(self) -> list[dict[str, Any]]:
        return self._read_events_from(self.path)

    @staticmethod
    def _read_events_from(path: Path) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if not path.exists():
            return events
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                events.append(value)
        return events

    @staticmethod
    def _render_event(event: dict[str, Any]) -> list[str]:
        event_type = event.get("type")
        if event_type == "log":
            return [
                f"**Harness log** (role: `{event.get('role', 'system')}`)",
                "",
                str(event.get("text", "")),
            ]
        if event_type == "state":
            return [f"State: `{event.get('state', 'unknown')}`"]
        if event_type == "setup":
            lines = ["### Setup conversation", ""]
            for message in event.get("messages", []):
                if not isinstance(message, dict):
                    continue
                role = message.get("role", "unknown")
                lines.extend((f"**{role}**", "", str(message.get("content") or ""), ""))
                if message.get("tool_calls"):
                    lines.extend(("Tool calls:", "```json", json.dumps(
                        message["tool_calls"], indent=2, ensure_ascii=False
                    ), "```", ""))
            return lines or ["(empty setup conversation)"]
        if event_type == "llm_request":
            return [
                f"Messages in prompt: `{len(event.get('messages', []))}`",
                "",
                "```json",
                json.dumps(event.get("messages", []), indent=2, ensure_ascii=False),
                "```",
            ]
        if event_type == "llm_response":
            return [
                "The model response:",
                "",
                str(event.get("content") or ""),
                "",
                "```json",
                json.dumps({
                    "tool_calls": event.get("tool_calls"),
                    "usage": event.get("usage"),
                    "cache_hit": event.get("cache_hit"),
                }, indent=2, ensure_ascii=False),
                "```",
            ]
        if event_type == "observer_request":
            return [
                f"**Observer request** (`{event.get('request_kind', 'unknown')}`)",
                "",
                "```json",
                json.dumps(event.get("messages", []), indent=2, ensure_ascii=False),
                "```",
            ]
        if event_type == "observer_response":
            if event.get("outcome") == "error":
                return [f"**Observer error:** {event.get('error', 'unknown error')}"]
            return [
                "**Observer response**",
                "",
                str(event.get("text") or ""),
            ]
        if event_type == "tool_interaction":
            return [
                f"Initiated by: `{event.get('initiated_by', 'unknown')}`",
                f"Tool: `{event.get('name', 'unknown')}`",
                "",
                "Arguments:",
                "```json",
                json.dumps(event.get("arguments", {}), indent=2, ensure_ascii=False),
                "```",
                "Result:",
                "```",
                str(event.get("result", "")),
                "```",
            ]
        return [
            "```json",
            json.dumps(event, indent=2, ensure_ascii=False),
            "```",
        ]


def render_transcript_file(
    source: Path,
    destination: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Render an existing JSONL transcript without creating a session artifact."""
    source = source.resolve()
    destination = destination or source.with_name("conversation.md")
    session_id = str((metadata or {}).get("session_id") or source.parent.name)
    events = TranscriptRecorder._read_events_from(source)
    content = TranscriptRecorder._render_document(
        events,
        session_id=session_id,
        metadata=metadata,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination
