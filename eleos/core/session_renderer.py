"""Standalone HTML renderer for a completed Eleos session directory."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError):
        return events
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _with_request_boundaries(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize current and legacy transcripts into request boundaries."""
    if any(event.get("type") == "llm_request_start" for event in events):
        return events
    if any(event.get("type") == "llm_pass_start" for event in events):
        normalized: list[dict[str, Any]] = []
        for original in events:
            event = dict(original)
            if event.get("type") == "llm_pass_start":
                event["type"] = "llm_request_start"
            elif event.get("type") == "llm_pass_end":
                event["type"] = "llm_request_end"
            if "pass_id" in event:
                event["request_id"] = event.pop("pass_id")
            normalized.append(event)
        return normalized
    normalized: list[dict[str, Any]] = []
    active_request: str | None = None
    sequence = 0
    for original in events:
        event = dict(original)
        event_type = event.get("type")
        if event_type == "llm_request":
            if active_request is not None:
                normalized.append({
                    "type": "llm_request_end",
                    "request_id": active_request,
                    "outcome": "legacy_inferred",
                })
            sequence += 1
            active_request = f"{event.get('state', 'llm')}-legacy-{sequence}"
            normalized.append({
                "type": "llm_request_start",
                "request_id": active_request,
                "state": event.get("state", "unknown"),
                "request_sequence": sequence,
                "inferred": True,
            })
            event["request_id"] = active_request
            event.setdefault("actor", "llm")
        elif active_request is not None:
            event["request_id"] = active_request
            if event_type == "llm_response":
                event.setdefault("actor", "llm")
            elif event_type == "tool_interaction":
                event.setdefault("initiated_by", "llm")
        elif event_type == "tool_interaction":
            event.setdefault("initiated_by", "harness")
        normalized.append(event)
        if event_type == "llm_response" and not event.get("tool_calls"):
            normalized.append({
                "type": "llm_request_end",
                "request_id": active_request,
                "outcome": "legacy_inferred",
            })
            active_request = None
    if active_request is not None:
        normalized.append({
            "type": "llm_request_end",
            "request_id": active_request,
            "outcome": "legacy_inferred",
        })
    return normalized


def _json_block(value: Any) -> str:
    return html.escape(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True))


def _text(value: Any) -> str:
    return html.escape(str(value or ""))


def _badge(label: str, class_name: str = "neutral") -> str:
    return f'<span class="badge {class_name}">{_text(label)}</span>'


def _event_html(event: dict[str, Any]) -> str:
    event_type = str(event.get("type", "event"))
    timestamp = _text(event.get("ts", ""))
    if event_type == "log":
        role = str(event.get("role", "system"))
        return (
            f'<article class="event log {html.escape(role)}" data-kind="log">'
            f'<header>{_badge("Harness log", "harness")} {_badge(role)} '
            f'<time>{timestamp}</time></header><p>{_text(event.get("text"))}</p></article>'
        )
    if event_type == "state":
        state = str(event.get("state", "unknown"))
        return (
            f'<article class="event state" data-kind="state">'
            f'<header>{_badge("State", "state")} {_badge(state)} '
            f'<time>{timestamp}</time></header>'
            f'<p>baseline={_text(event.get("baseline_time_s"))} s; '
            f'best={_text(event.get("best_time_s"))} s</p></article>'
        )
    if event_type == "llm_request":
        messages = event.get("messages", [])
        return (
            f'<article class="event llm-request" data-kind="prompt">'
            f'<header>{_badge("Prompt sent to LLM", "llm")} '
            f'{_badge(f"{len(messages)} messages")} <time>{timestamp}</time></header>'
            f'<details><summary>Show complete prompt</summary>'
            f'<pre>{_json_block(messages)}</pre></details></article>'
        )
    if event_type == "llm_response":
        tool_calls = event.get("tool_calls")
        return (
            f'<article class="event llm-response" data-kind="response">'
            f'<header>{_badge("Response from LLM", "llm")} '
            f'{_badge("tool calls" if tool_calls else "text only")} '
            f'<time>{timestamp}</time></header><div class="response">'
            f'{_text(event.get("content"))}</div>'
            f'<details><summary>Usage and requested tools</summary><pre>{_json_block({"tool_calls": tool_calls, "usage": event.get("usage"), "cache_hit": event.get("cache_hit")})}</pre></details></article>'
        )
    if event_type == "observer_request":
        return (
            f'<article class="event llm-request" data-kind="observer">'
            f'<header>{_badge("Observer request", "llm")} '
            f'{_badge(event.get("request_kind", "unknown"))} '
            f'<time>{timestamp}</time></header>'
            f'<details><summary>Show supplied evidence</summary>'
            f'<pre>{_json_block(event.get("messages", []))}</pre></details></article>'
        )
    if event_type == "observer_response":
        outcome = str(event.get("outcome", "unknown"))
        content = event.get("text") or event.get("error") or ""
        return (
            f'<article class="event llm-response" data-kind="observer">'
            f'<header>{_badge("Observer response", "llm")} '
            f'{_badge(outcome, "error" if outcome == "error" else "success")} '
            f'<time>{timestamp}</time></header>'
            f'<div class="response">{_text(content)}</div></article>'
        )
    if event_type == "tool_interaction":
        initiator = str(event.get("initiated_by", "unknown"))
        class_name = "llm" if initiator == "llm" else "harness"
        result_status = str(event.get("result_status", "returned"))
        status_badge = _badge(
            f"tool {result_status}",
            "error" if result_status == "error" else "success",
        )
        error_badge = (
            _badge(str(event["error_type"]), "error")
            if event.get("error_type") else ""
        )
        return (
            f'<article class="event tool" data-kind="tool">'
            f'<header>{_badge("Tool interaction", "tool")} '
            f'{_badge(f"initiated by {initiator}", class_name)} '
            f'{_badge(event.get("name", "unknown"))} {status_badge} {error_badge} '
            f'<time>{timestamp}</time></header>'
            f'<details><summary>Arguments</summary><pre>{_json_block(event.get("arguments", {}))}</pre></details>'
            f'<details><summary>Result</summary><pre>{_text(event.get("result"))}</pre></details></article>'
        )
    if event_type == "setup":
        return (
            f'<article class="event setup" data-kind="setup">'
            f'<header>{_badge("Setup conversation", "harness")} '
            f'<time>{timestamp}</time></header><details open><summary>Messages</summary>'
            f'<pre>{_json_block(event.get("messages", []))}</pre></details></article>'
        )
    return (
        f'<article class="event" data-kind="{html.escape(event_type)}">'
        f'<header>{_badge(event_type)} <time>{timestamp}</time></header>'
        f'<pre>{_json_block(event)}</pre></article>'
    )


def _timeline(events: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    active_request: str | None = None
    request_events: list[dict[str, Any]] = []

    def flush_request() -> None:
        nonlocal active_request, request_events
        if active_request is None:
            return
        start = next((item for item in request_events if item.get("type") == "llm_request_start"), {})
        phase = start.get("state", "unknown")
        sequence = start.get("request_sequence")
        content = "".join(_event_html(item) for item in request_events if item.get("type") not in {"llm_request_start", "llm_request_end"})
        outcome = next((item.get("outcome") for item in request_events if item.get("type") == "llm_request_end"), "incomplete")
        sequence_badge = _badge(f"sequence {sequence}") if sequence is not None else ""
        blocks.append(
            f'<section class="request" data-search="{html.escape(active_request + " " + str(phase))}">'
            f'<div class="request-title"><span>LLM Request <code>{_text(active_request)}</code></span>'
            f'{_badge(str(phase), "state")} {sequence_badge} {_badge(str(outcome))}</div>{content}</section>'
        )
        active_request = None
        request_events = []

    for event in events:
        event_request = event.get("request_id")
        if event.get("type") == "llm_request_start":
            flush_request()
            active_request = str(event_request or "unknown")
            request_events = [event]
        elif active_request is not None:
            request_events.append(event)
            if event.get("type") == "llm_request_end":
                flush_request()
        else:
            flush_request()
            blocks.append(f'<div class="outside-event">{_event_html(event)}</div>')
    flush_request()
    return "\n".join(blocks)


def _artifact_sections(session_dir: Path, manifest: dict[str, Any]) -> str:
    sections: list[str] = []
    root = session_dir.resolve()
    names = [str(name) for name in manifest.get("artifacts", [])]
    for name in names:
        if name in {"transcript.jsonl", "conversation.md", "report.md"}:
            continue
        path = (root / name).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            continue
        if not path.is_file():
            continue
        if path.suffix == ".json" or path.suffix == ".jsonl":
            if path.suffix == ".json":
                value: Any = _read_json(path)
            else:
                value = _read_events(path)
            body = f"<pre>{_json_block(value)}</pre>"
        else:
            body = f"<pre>{_text(path.read_text(encoding='utf-8'))}</pre>"
        sections.append(
            f'<details class="artifact"><summary>{_text(name)}</summary>{body}</details>'
        )
    return "\n".join(sections) or "<p>No supporting artifacts found.</p>"


def _final_report(session_dir: Path) -> str:
    """Render the session report prominently instead of hiding it as an artifact."""
    try:
        content = (session_dir / "report.md").read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return '<p class="muted">No report.md was produced for this session.</p>'
    return f'<article class="final-report"><pre>{_text(content)}</pre></article>'


def render_session_html(session_dir: Path, destination: Path | None = None) -> Path:
    """Render transcript and supporting session artifacts into one self-contained HTML file."""
    session_dir = session_dir.resolve()
    manifest = _read_json(session_dir / "session.json")
    events = _with_request_boundaries(_read_events(session_dir / "transcript.jsonl"))
    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    destination = destination or session_dir / "conversation.html"
    status = str(manifest.get("status", "unknown"))
    title = f"Eleos session {manifest.get('session_id', session_dir.name)}"
    context = {
        "status": status,
        "target": metadata.get("target", "unknown"),
        "mode": metadata.get("optimization_mode", "unknown"),
        "objective": metadata.get("objective", "unknown"),
        "events": len(events),
    }
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_text(title)}</title>
<style>
:root {{ color-scheme: dark; --bg:#11151a; --panel:#1a2129; --panel2:#222b35; --text:#e7edf3; --muted:#9aa8b5; --line:#344250; --blue:#79b8ff; --green:#8bd5a8; --amber:#f2c879; --red:#ff9b9b; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:var(--text); font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; }}
header.top {{ position:sticky; top:0; z-index:2; padding:18px 24px; background:rgba(17,21,26,.96); border-bottom:1px solid var(--line); backdrop-filter:blur(8px); }}
h1 {{ margin:0 0 8px; font-size:20px; }} h2 {{ margin:28px 0 12px; font-size:16px; }} code,pre {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
.summary {{ display:flex; gap:8px; flex-wrap:wrap; color:var(--muted); }} .badge {{ display:inline-block; padding:2px 7px; border:1px solid var(--line); border-radius:999px; color:var(--muted); font-size:12px; }}
.badge.llm {{ color:var(--blue); border-color:#35658e; }} .badge.harness {{ color:var(--green); border-color:#39724f; }} .badge.tool {{ color:var(--amber); border-color:#7c6330; }} .badge.state {{ color:#c9b5ff; border-color:#66549a; }} .badge.error {{ color:#ff8f8f; border-color:#8f3f3f; }} .badge.success {{ color:#8ee0a8; border-color:#39724f; }}
main {{ max-width:1180px; margin:0 auto; padding:0 24px 48px; }} .toolbar {{ display:flex; gap:10px; margin:18px 0; }} input {{ width:min(520px,100%); padding:9px 11px; color:var(--text); background:var(--panel); border:1px solid var(--line); border-radius:6px; }}
.request {{ margin:14px 0; padding:0 14px 14px; border:1px solid #315477; border-left:4px solid var(--blue); border-radius:7px; background:var(--panel); }} .request-title {{ display:flex; align-items:center; gap:8px; padding:12px 2px; font-weight:600; }}
.event {{ margin:9px 0; padding:10px 12px; background:var(--panel2); border:1px solid var(--line); border-radius:6px; }} .event header {{ display:flex; align-items:center; gap:7px; color:var(--muted); }} time {{ margin-left:auto; font-size:11px; color:var(--muted); }} .event p {{ margin:8px 0 0; white-space:pre-wrap; }} .response {{ margin:9px 0; white-space:pre-wrap; }}
details {{ margin-top:8px; }} summary {{ cursor:pointer; color:var(--blue); }} pre {{ margin:8px 0 0; padding:10px; max-height:420px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; background:#0d1115; border:1px solid #2a333d; border-radius:5px; color:#d5dee7; }}
.final-report pre {{ max-height:none; padding:16px; }} .muted {{ color:var(--muted); }}
.support {{ margin-top:38px; }} .artifact {{ margin:8px 0; padding:9px 12px; background:var(--panel); border:1px solid var(--line); border-radius:6px; }} .outside-event {{ margin:10px 0; }}
.hidden {{ display:none !important; }}
</style></head><body>
<header class="top"><h1>{_text(title)}</h1><div class="summary">{_badge(context['status'], 'state')} {_badge(f"{context['mode']} mode")} {_badge(f"{context['events']} events")} <span>{_text(context['target'])}</span><span>{_text(context['objective'])}</span></div></header>
<main><div class="toolbar"><input id="filter" placeholder="Filter requests and events..."></div><h2>Conversation timeline</h2><section id="timeline">{_timeline(events)}</section><section class="support"><h2>Final report</h2>{_final_report(session_dir)}</section><section class="support"><h2>Supporting artifacts</h2>{_artifact_sections(session_dir, manifest)}</section></main>
<script>const input=document.getElementById('filter');input.addEventListener('input',()=>{{const q=input.value.toLowerCase();document.querySelectorAll('.request,.outside-event').forEach(e=>e.classList.toggle('hidden',q&&!e.innerText.toLowerCase().includes(q)));}});</script>
</body></html>"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html_doc, encoding="utf-8")
    return destination
