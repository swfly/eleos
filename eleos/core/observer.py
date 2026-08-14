"""Read-only session observer backed by a separate LLM request stream."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from eleos.core.session_artifacts import redact_sensitive_text
from eleos.core.transcript import TranscriptRecorder
from eleos.engine.events import EventBus, EventKind
from eleos.llm import CachedLLMClient
from eleos.messages import LogMessage


_OBSERVER_SYSTEM_PROMPT = """You are the read-only Observer for one Eleos session.
Explain what the session evidence says in concise, plain language. Use only the
evidence supplied in this request. Clearly distinguish recorded facts from uncertainty.
Do not advise or control the Worker, propose code changes, invent missing events, or
claim access to files, tools, or logs not shown here. For a user question, answer in the
user's language. You may respond normally to greetings and clarification requests, but
must not invent session facts. If the supplied evidence does not support a factual
answer, say that the current session logs do not contain enough relevant evidence."""

class Observer:
    """Interpret lifecycle summaries and answer questions from bounded logs only."""

    def __init__(
        self,
        *,
        project_dir: Path,
        model: str,
        reasoning_effort: str | None = None,
        events: EventBus,
        transcript: TranscriptRecorder,
        cache_enabled: bool = True,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._events = events
        self._transcript = transcript
        self._transcript_path = transcript.path
        self._llm = CachedLLMClient(project_dir, enabled=cache_enabled)

    @property
    def cache_stats(self):
        """Expose Observer cache counters for the session cache report."""
        return self._llm.cache.stats

    async def explain(self, node: str, summary: str) -> str | None:
        """Explain one fixed lifecycle node without affecting Worker execution."""
        evidence = self._recent_evidence()
        prompt = (
            f"Lifecycle node: {node}\n\n"
            f"Harness summary:\n{summary.strip()}\n\n"
            f"Recent session evidence:\n{evidence or '(none)'}\n\n"
            "Explain what this transition/result means to the user."
        )
        return await self._complete("lifecycle", prompt, node=node)

    async def summarize_direction(
        self,
        *,
        direction: str,
        outcome: str,
        description: str,
        time_s: float | None,
    ) -> str | None:
        """Compress one completed direction into durable strategy memory."""
        timing = f"{time_s:.4f}s" if time_s is not None else "not measured"
        prompt = (
            "Summarize this completed Eleos direction for the next strategy decision.\n\n"
            f"Direction:\n{direction.strip()}\n\n"
            f"Mechanical outcome: {outcome}\n"
            f"Timing: {timing}\n"
            f"Recorded result:\n{description.strip() or '(none)'}\n\n"
            "Return exactly one line beginning with SUMMARY:. After the marker, write "
            "roughly 100 characters (prefer 80-140) in the language used by the "
            "direction/result. Include the attempted idea, decisive evidence or result, "
            "and the consequence for future strategy. Do not add advice unsupported by "
            "the supplied evidence, markdown, or hidden reasoning."
        )
        text = await self._complete(
            "direction_summary",
            prompt,
            emit=False,
            outcome=outcome,
        )
        if not text:
            return None
        summary = re.sub(r"^\s*SUMMARY\s*:\s*", "", text, flags=re.IGNORECASE)
        summary = " ".join(summary.split())
        if len(summary) > 180:
            summary = summary[:177].rstrip() + "..."
        if not summary:
            return None
        await self._emit(f"Direction summary: {summary}")
        return summary

    async def answer(self, question: str) -> str:
        """Answer every user query through the read-only Observer conversation."""
        question = question.strip()
        if not question:
            raise ValueError("observer question cannot be empty")
        evidence = self._query_evidence(question)
        prompt = (
            f"User question:\n{question}\n\n"
            f"Retrieved session evidence:\n{evidence or '(none recorded yet)'}\n\n"
            "Answer the question from this evidence only. Cite concrete recorded events "
            "or results when useful."
        )
        answer = await self._complete("query", prompt, question=question)
        return answer or "Observer could not complete the requested log interpretation."

    async def _complete(
        self,
        request_kind: str,
        prompt: str,
        *,
        emit: bool = True,
        **metadata: Any,
    ) -> str | None:
        self._record("observer_request", {
            "actor": "observer",
            "request_kind": request_kind,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "messages": [
                {"role": "system", "content": _OBSERVER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            **metadata,
        })
        try:
            result = await self._llm.complete(
                model=self.model,
                messages=[
                    {"role": "system", "content": _OBSERVER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                tools=[],
                temperature=0.0,
                reasoning_effort=self.reasoning_effort,
            )
            text = (result.content or "").strip()
            if not text:
                raise RuntimeError("provider returned an empty response")
        except Exception as error:
            detail = redact_sensitive_text(f"{type(error).__name__}: {error}")[:1000]
            self._record("observer_response", {
                "actor": "observer",
                "request_kind": request_kind,
                "outcome": "error",
                "error": detail,
                **metadata,
            })
            await self._emit(f"Observer unavailable: {detail}")
            return None
        self._record("observer_response", {
            "actor": "observer",
            "request_kind": request_kind,
            "outcome": "answered",
            "text": text,
            "usage": result.usage,
            "cache_hit": result.cache_hit,
            **metadata,
        })
        if emit:
            await self._emit(text)
        return text

    async def _emit(self, text: str) -> None:
        await self._events.emit(
            EventKind.LOG,
            LogMessage(text=text, role="observer"),
        )

    def _record(self, event_type: str, payload: dict[str, Any]) -> None:
        self._transcript.record(event_type, {"ts": time.time(), **payload})

    def _recent_evidence(self, *, max_events: int = 12, max_chars: int = 10_000) -> str:
        rendered = [
            self._render_event(event)
            for event in self._read_events()
            if not str(event.get("type", "")).startswith("observer_")
        ]
        return self._bounded_join([item for item in rendered if item], max_events, max_chars)

    def _query_evidence(
        self, question: str, *, max_events: int = 10, max_chars: int = 12_000
    ) -> str:
        all_events = self._read_events()
        events = [
            event for event in all_events
            if not str(event.get("type", "")).startswith("observer_")
        ]
        normalized = question.casefold()
        terms = self._query_terms(normalized)
        scored: list[tuple[int, int, str]] = []
        rendered_events: list[str] = []
        for index, event in enumerate(events):
            rendered = self._render_event(event)
            if not rendered:
                continue
            rendered_events.append(rendered)
            haystack = rendered.casefold()
            score = 8 if normalized in haystack else sum(
                min(3, haystack.count(term)) for term in terms if term in haystack
            )
            if score:
                scored.append((score, index, self._focused_excerpt(rendered, terms)))
        focused_evidence = ""
        if scored:
            selected = sorted(
                scored, key=lambda item: (item[0], item[1]), reverse=True
            )
            selected = sorted(selected[:max_events], key=lambda item: item[1])
            focused_evidence = self._bounded_join(
                [item[2] for item in selected], max_events, max_chars - 6_000
            )
        recent_evidence = self._bounded_join(
            rendered_events, max_events, max_chars - 6_000
        )
        attempt_index = self._attempt_summary_index(all_events)
        query_context = self._recent_query_context(all_events, max_chars=2_500)
        sections = []
        if attempt_index:
            sections.append(f"Complete direction summary index:\n{attempt_index}")
        if query_context:
            sections.append(f"Recent Observer conversation:\n{query_context}")
        if focused_evidence:
            sections.append(f"Focused matching evidence:\n{focused_evidence}")
        if recent_evidence:
            sections.append(f"Recent session evidence:\n{recent_evidence}")
        return "\n\n".join(sections)

    @staticmethod
    def _attempt_summary_index(events: list[dict[str, Any]]) -> str:
        """Render every completed direction from durable harness outcomes."""
        summaries: list[str] = []
        for event in events:
            if str(event.get("type", "")) != "branch_outcome":
                continue
            sequence = event.get("sequence", "?")
            status = str(event.get("status") or "unknown")
            summary = " ".join(str(
                event.get("summary") or event.get("description") or "(no summary)"
            ).split())
            summaries.append(f"- #{sequence} [{status}]: {summary[:300]}")
        return "\n".join(summaries)

    @staticmethod
    def _recent_query_context(
        events: list[dict[str, Any]], *, max_turns: int = 3, max_chars: int = 2_500
    ) -> str:
        """Render bounded Observer query turns for follow-up resolution."""
        messages: list[str] = []
        for event in events:
            event_type = str(event.get("type", ""))
            request_kind = str(event.get("request_kind", ""))
            if event_type in {"observer_query", "observer_request"} and (
                event_type == "observer_query" or request_kind == "query"
            ):
                question = str(event.get("question") or "").strip()
                if question:
                    messages.append(f"User: {question}")
            elif event_type == "observer_response" and request_kind == "query":
                text = str(event.get("text") or "").strip()
                if text:
                    messages.append(f"Observer: {text}")
        return Observer._bounded_join(messages, max_turns * 2, max_chars)

    def _read_events(self) -> list[dict[str, Any]]:
        return TranscriptRecorder._read_events_from(self._transcript_path)

    @staticmethod
    def _query_terms(question: str) -> tuple[str, ...]:
        ascii_words = re.findall(r"[a-z0-9_./:\\-]{2,}", question)
        cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", question)
        cjk_terms = [
            run[index:index + 2]
            for run in cjk_runs
            for index in range(len(run) - 1)
        ]
        ignored = {
            "the", "what", "why", "how", "did", "does", "this", "that",
            "with", "from", "fail", "failed", "failure", "error",
            "为什么", "什么", "怎么", "如何", "是否", "这个", "那个",
            "失败", "错误", "报错", "问题", "原因",
        }
        return tuple(dict.fromkeys(
            word for word in (*ascii_words, *cjk_terms) if word not in ignored
        ))

    @staticmethod
    def _focused_excerpt(text: str, terms: tuple[str, ...], limit: int = 2400) -> str:
        if len(text) <= limit:
            return text
        folded = text.casefold()
        positions = [folded.find(term) for term in terms if folded.find(term) >= 0]
        center = min(positions) if positions else len(text)
        start = max(0, min(center - limit // 3, len(text) - limit))
        prefix = "..." if start else ""
        suffix = "..." if start + limit < len(text) else ""
        return prefix + text[start:start + limit] + suffix

    @staticmethod
    def _bounded_join(items: list[str], max_items: int, max_chars: int) -> str:
        selected: list[str] = []
        used = 0
        for item in reversed(items):
            item = item.strip()
            if not item:
                continue
            remaining = max_chars - used
            if remaining <= 0 or len(selected) >= max_items:
                break
            selected.append(item[-remaining:])
            used += min(len(item), remaining)
        return "\n\n".join(reversed(selected))

    @staticmethod
    def _render_event(event: dict[str, Any]) -> str:
        event_type = str(event.get("type", "event"))
        timestamp = event.get("ts", "")
        prefix = f"[{timestamp}] {event_type}"
        if event_type == "log":
            return f"{prefix} ({event.get('role', 'system')}): {event.get('text', '')}"
        if event_type == "state":
            return f"{prefix}: {event.get('state', 'unknown')}"
        if event_type == "llm_response":
            return f"{prefix}: {event.get('content') or ''}"
        if event_type == "tool_interaction":
            return (
                f"{prefix}: tool={event.get('name', 'unknown')} "
                f"arguments={json.dumps(event.get('arguments', {}), ensure_ascii=False)} "
                f"result={event.get('result', '')}"
            )
        if event_type in {
            "branch_outcome", "context_handoff", "user_intervention",
            "provider_reconnect", "session_end", "checkpoint",
        }:
            payload = {key: value for key, value in event.items() if key != "session_id"}
            return f"{prefix}: {json.dumps(payload, ensure_ascii=False, default=str)}"
        return ""
