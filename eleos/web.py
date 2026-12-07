"""Local web console for Eleos.

The console is deliberately a thin presentation layer.  It owns a small
threaded HTTP server and runs the existing setup/engine objects in one asyncio
loop; all project behaviour remains described by the accepted SessionContract.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import os
import math
from enum import Enum
from dataclasses import asdict, is_dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time
from urllib.parse import parse_qs, urlparse

from eleos.core.session_artifacts import SessionArtifacts, redact_sensitive_text
from eleos.core.transcript import TranscriptRecorder
from eleos.core.user_input import UserInputMailbox
from eleos.web_inputs import available_models, load_baseline_kit, pick_native_folder
from eleos.engine.events import EventKind
from eleos.engine.session import EngineConfig, EngineSession
from eleos.engine.setup import SetupAssistant, SetupProgress, SetupState
from eleos.core.constraints import normalize_constraints
from eleos.core.hypotheses import HypothesisLibrary
from eleos.projects import OptimizationMode, PlanOverrides


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Enum):
        return value.name.lower()
    return value


def _safe_text(value, limit=4000):
    text = str(value or "")
    return text if len(text) <= limit else text[: limit - 3] + "..."


class WebJob:
    """One browser-owned Eleos workflow running in a private asyncio loop."""

    def __init__(self, project_dir: Path, defaults: dict | None = None):
        self.project_dir = project_dir.resolve()
        self.defaults = defaults or {}
        self.lock = threading.RLock()
        self.status = "idle"
        self.phase = "idle"
        self.started = None
        self.finished = None
        self.error = None
        self.options: dict = {}
        self.logs: list[dict] = []
        self.rounds: list[dict] = []
        self.state: dict = {}
        self.setup: SetupAssistant | None = None
        self.engine: EngineSession | None = None
        self.artifacts: SessionArtifacts | None = None
        self.transcript: TranscriptRecorder | None = None
        self.session_id: str | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: threading.Thread | None = None
        self.shutdown: asyncio.Event | None = None
        self.engine_task: asyncio.Task | None = None
        self.preflight_task: asyncio.Task | None = None
        self.event_task: asyncio.Task | None = None
        self.main_task: asyncio.Task | None = None
        self.action_lock: asyncio.Lock | None = None
        self.user_input = UserInputMailbox()
        self.subscribers: set[Queue] = set()

    def _broadcast(self, event: str, data: dict | None = None) -> None:
        message = {"event": event, "data": data if data is not None else self.snapshot(), "time": time.time()}
        with self.lock:
            subscribers = tuple(self.subscribers)
        for subscriber in subscribers:
            try:
                subscriber.put_nowait(message)
            except Full:
                try:
                    subscriber.get_nowait()
                except Empty:
                    pass
                try:
                    subscriber.put_nowait(message)
                except Full:
                    pass

    def log(self, text: str, role: str = "system") -> None:
        if not str(text).strip():
            return
        redacted = _safe_text(
            redact_sensitive_text(str(text), (self.options.get("api_key", ""),))
        )
        row = {"time": time.time(), "role": role, "text": redacted}
        with self.lock:
            self.logs.append(row)
            del self.logs[:-600]
        if self.transcript is not None:
            try:
                self.transcript.record("log", {
                    "actor": "harness",
                    "role": role,
                    "text": redacted,
                    "source": "web",
                })
            except OSError:
                # A UI log must remain visible even if the project directory
                # becomes temporarily unavailable. The archive path is still
                # exposed so the failure can be diagnosed from the server.
                pass
        self._broadcast("log", self.logs[-1])
        self._broadcast("snapshot")

    def progress(self, progress: SetupProgress) -> None:
        def tool_call_summary() -> str:
            args = progress.arguments or {}
            if progress.tool_name == "run_contract_command":
                command = args.get("command") if isinstance(args, dict) else None
                if isinstance(command, dict):
                    label = str(command.get("label") or "")
                    argv = command.get("argv") or []
                    argv_text = " ".join(str(item) for item in argv)
                    cwd = str(command.get("cwd") or ".")
                    detail = f"{label + ': ' if label else ''}{argv_text} (cwd={cwd})"
                    return _safe_text(redact_sensitive_text(detail), 1800)
            if progress.tool_name == "run_shell" and isinstance(args, dict):
                return _safe_text(redact_sensitive_text(str(args.get("command") or "")), 1800)
            if isinstance(args, dict):
                for key in ("path", "pattern", "file_pattern"):
                    if args.get(key):
                        return _safe_text(redact_sensitive_text(f"{key}={args[key]}"), 900)
            return ""

        tool_detail = tool_call_summary()
        result_detail = _safe_text(
            redact_sensitive_text(progress.result_preview or ""), 1600
        )
        labels = {
            "inventory_start": "Scanning a bounded repository map...",
            "inventory_complete": f"Repository map ready ({progress.result_chars} characters).",
            "llm_request": f"LLM request {progress.request_sequence} started ({progress.phase}).",
            "provider_post_started": f"Submitting provider request {progress.request_sequence} (attempt {progress.result_chars}).",
            "provider_post_completed": f"Provider POST returned in {progress.elapsed_s:.2f}s.",
            "provider_stream_started": f"Provider stream started after {progress.elapsed_s:.2f}s.",
            "llm_response": f"LLM request {progress.request_sequence} returned {progress.tool_count} tool call(s).",
            "preflight_start": "Running contract measurement and validation preflight...",
            "preflight_complete": f"Contract preflight passed in {progress.elapsed_s:.1f}s.",
            "preflight_error": (
                f"Contract preflight failed after {progress.elapsed_s:.1f}s; "
                "the workload has not started. Init is diagnosing the contract."
            ),
            "provider_reconnect": "Provider disconnected; retrying...",
            "provider_paused": "Provider request paused; enter context or Continue to retry.",
            "tool_call": (
                f"Init 调用 {progress.tool_name}"
                + (f"\n{tool_detail}" if tool_detail else "")
            ),
            "tool_result": (
                f"Init 结果 {progress.tool_name} ({progress.result_chars} chars)"
                + (f"\n{result_detail}" if result_detail else "")
            ),
        }
        self.log(labels.get(progress.kind, progress.kind), "system")

    def snapshot(self) -> dict:
        with self.lock:
            started, finished = self.started, self.finished
            checkpoint = self.artifacts.session_dir / "checkpoint.json" if self.artifacts else None
            try:
                exploration_version = str(checkpoint.stat().st_mtime_ns) if checkpoint else ""
            except OSError:
                exploration_version = ""
            payload = {
                "status": self.status,
                "phase": self.phase,
                "started": started,
                "finished": finished,
                "elapsed_s": (time.time() - started) if started and not finished else ((finished or time.time()) - started if started else 0),
                "error": self.error,
                "project_dir": str(self.project_dir),
                "session_id": self.session_id,
                "archive_dir": str(self.artifacts.session_dir) if self.artifacts else None,
                "transcript_path": str(self.transcript.path) if self.transcript else None,
                "archive_status": (
                    self.artifacts._manifest.get("status")
                    if self.artifacts is not None else None
                ),
                "options": _jsonable({
                    key: value for key, value in self.options.items()
                    if key in {"model", "target", "objective", "mode", "kit_path", "resume"}
                }),
                "logs": list(self.logs[-600:]),
                "rounds": list(self.rounds[-100:]),
                "exploration_version": exploration_version,
                "state": dict(self.state),
                "setup_state": self.setup.state.value if self.setup else None,
                "setup_recovery": bool(
                    self.setup and (
                        getattr(self.setup, "_preflight_failures", None)
                        or getattr(self.setup, "_contract_failures", None)
                    )
                ),
                "last_preflight_failure": (
                    redact_sensitive_text(
                        str((getattr(self.setup, "_preflight_failures", None) or [""])[-1]),
                        (self.options.get("api_key", ""),),
                    )
                    if self.setup and getattr(self.setup, "_preflight_failures", None)
                    else None
                ),
                "observer_available": self.engine is not None,
                "contract": self._contract_summary(),
            }
        return payload

    def _contract_summary(self):
        if not self.engine or not self.engine.config.session_contract:
            return None
        contract = self.engine.config.session_contract
        return {
            "target": contract.plan.target,
            "workload": contract.workload,
            "objective": contract.objective,
            "mode": contract.mode.value,
            "goal": contract.goal.value,
            "constraints": list(contract.constraints),
        }

    def subscribe(self) -> Queue:
        queue = Queue(maxsize=16)
        with self.lock:
            self.subscribers.add(queue)
        queue.put({"event": "snapshot", "data": self.snapshot(), "time": time.time()})
        return queue

    def unsubscribe(self, queue: Queue) -> None:
        with self.lock:
            self.subscribers.discard(queue)

    def start(self, options: dict) -> tuple[bool, str]:
        options = dict(options)
        with self.lock:
            if self.status in {"running", "starting", "stopping"}:
                return False, "A session is already running."
        if self.thread and self.thread.is_alive():
            ok, message = self.reset()
            if not ok:
                return ok, message
        with self.lock:
            if self.status in {"running", "starting", "stopping"}:
                return False, "A session is already running."
            self.project_dir = Path(options.get("project_dir") or self.project_dir).resolve()
            self.user_input = UserInputMailbox()
            self.status = "starting"
            self.phase = "starting"
            self.started = time.time()
            self.finished = None
            self.error = None
            self.options = dict(options)
            self.logs = []
            self.rounds = []
            self.state = {}
            self.setup = None
            self.engine = None
            self.artifacts = None
            self.transcript = None
            self.session_id = None
            if not options.get("resume"):
                self.artifacts = SessionArtifacts(self.project_dir, {
                    "title": options.get("objective") or options.get("target") or "Web session",
                    "target": options.get("target"),
                    "workload": options.get("workload"),
                    "objective": options.get("objective"),
                    "model": options.get("model"),
                    "reasoning_effort": options.get("reasoning_effort"),
                    "optimization_mode": options.get("mode"),
                    "web_started": True,
                })
                self.transcript = TranscriptRecorder(self.artifacts)
                self.session_id = self.artifacts.session_id
                self.transcript.record("session_start", {
                    "actor": "harness",
                    "source": "web",
                    "project_dir": str(self.project_dir),
                    "options": _jsonable({
                        key: value for key, value in options.items()
                        if key not in {"api_key", "initial_context"}
                    }),
                })
            self.thread = threading.Thread(target=self._thread_main, name="eleos-web-job", daemon=True)
            self.thread.start()
        self._broadcast("snapshot")
        return True, "Session started."

    def _thread_main(self) -> None:
        saved_env = {name: os.environ.get(name) for name in ("OPENAI_API_KEY", "OPENAI_API_BASE")}
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop
        self.shutdown = asyncio.Event()
        self.action_lock = asyncio.Lock()
        try:
            if self.status == "stopping":
                raise asyncio.CancelledError
            self.main_task = loop.create_task(self._initialize())
            loop.run_until_complete(self.main_task)
        except asyncio.CancelledError:
            pass
        except Exception as error:  # pragma: no cover - presentation boundary
            self._fail(error)
        finally:
            if self.engine is None:
                self._persist_setup_transcript()
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()
            for name, value in saved_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            with self.lock:
                self.loop = None
                if self.status in {"running", "starting", "stopping"}:
                    self.status = "stopped"
                self.finished = self.finished or time.time()
            self._broadcast("snapshot")

    async def _initialize(self) -> None:
        options = self.options
        if options.get("api_key"):
            os.environ["OPENAI_API_KEY"] = str(options["api_key"])
        if options.get("api_base"):
            os.environ["OPENAI_API_BASE"] = str(options["api_base"])
        if options.get("resume"):
            self.phase = "running"
            engine = EngineSession.from_archive(self.project_dir, str(options["resume"]), user_input=self.user_input)
            engine.config = self._apply_model_selection(engine.config)
            self.engine = engine
            self.artifacts = self.engine._session_artifacts
            self.transcript = TranscriptRecorder(self.artifacts)
            self.session_id = self.artifacts.session_id
            config = self.engine.config
            self.log(f"Resuming session {self.session_id} with {config.model} "
                     f"(reasoning effort: {config.reasoning_effort or 'provider default'}).")
            await self._start_engine_task()
        else:
            self.phase = "init"
            self.setup = SetupAssistant(
                self.project_dir,
                model=options.get("model") or "gpt-4o-mini",
                reasoning_effort=options.get("reasoning_effort") or None,
                cache_enabled=bool(options.get("cache_enabled", True)),
                plan_overrides=options.get("plan_overrides") or PlanOverrides(),
                constraints=tuple(options.get("constraints") or ()),
                initial_context=tuple(options.get("initial_context") or ()),
                optimization_mode=OptimizationMode(options["mode"]) if options.get("mode") else None,
                progress_callback=self.progress,
                user_input=self.user_input,
            )
            greeting = await self.setup.start()
            self.status = "running"
            self.phase = "init"
            self.log(f"Project: {self.project_dir}")
            self.log(greeting.text, "agent")
            request = (
                "Configure this browser-started improvement session. Inspect the project, "
                "construct and submit a complete SessionContract, present the accepted "
                "SESSION_PROPOSAL, and let the harness run automatic preflight.\n"
                f"target hint: {options.get('target') or 'none; infer from the objective and project'}\n"
                f"workload: {options.get('workload') or 'none'}\n"
                f"additional user objective: {options.get('objective') or 'Use the goal and objective from the supplied Baseline Kit; ask if missing.'}\n"
                f"category hint: {options.get('mode') or 'none; infer from the measured workflow'}"
            )
            assert self.action_lock is not None
            async with self.action_lock:
                reply = await self.setup.respond(request)
                self.log(reply.text, "agent")
                await self._handle_setup_reply(reply)
            self._broadcast("snapshot")
            while self.engine is None:
                if self.setup.state == SetupState.AWAITING_PREFLIGHT:
                    self.phase = "preflight"
                    reply = await self.setup.run_preflight()
                else:
                    self.phase = "awaiting_input"
                    self._broadcast("snapshot")
                    await self.user_input.wait()
                    self.phase = "init"
                    reply = await self.setup.respond("")
                if reply.text:
                    self.log(reply.text, "agent")
                await self._handle_setup_reply(reply)
        assert self.shutdown is not None
        await self.shutdown.wait()

    async def submit_input(self, text: str) -> None:
        if not text.strip():
            return
        if not self.loop or not self.shutdown:
            return
        if self.status not in {"running", "starting"}:
            raise ValueError("当前会话已结束，请新建会话。")
        self.log(text, "user")
        if text.casefold() in {"/continue", "continue", "继续"} and self.engine:
            resumed = await self.engine.resume_provider()
            self.log("Retrying the paused provider request." if resumed else "No provider request is currently paused.")
            return
        self.user_input.put(text)
        self.log("Context queued for the next LLM request.")
        return

    def _apply_model_selection(self, config: EngineConfig) -> EngineConfig:
        model = self.options.get("model") or config.model
        effort = self.options.get("reasoning_effort", config.reasoning_effort)
        separate_observer = config.observer_model and config.observer_model != config.model
        return replace(
            config, model=model, reasoning_effort=effort,
            observer_model=self.options.get("observer_model") or (
                config.observer_model if separate_observer else model
            ),
            observer_reasoning_effort=config.observer_reasoning_effort if separate_observer else effort,
        )

    async def _handle_setup_reply(self, reply) -> None:
        self._persist_setup_transcript()
        if reply.config is not None:
            config = self._apply_model_selection(reply.config)
            options = self.options
            config = replace(
                config,
                cache_enabled=bool(options.get("cache_enabled", True)),
                plan_overrides=options.get("plan_overrides") or config.plan_overrides,
                benchmark_runs=(
                    int(options["benchmark_runs"])
                    if options.get("benchmark_runs") is not None
                    else config.benchmark_runs
                ),
                minimum_improvement=(
                    float(options["minimum_improvement"])
                    if options.get("minimum_improvement") is not None
                    else config.minimum_improvement
                ),
                trial_timeout_s=(
                    float(options["trial_timeout_s"])
                    if options.get("trial_timeout_s") is not None
                    else config.trial_timeout_s
                ),
                constraints=tuple(dict.fromkeys((
                    *config.constraints,
                    *(options.get("constraints") or ()),
                ))),
            )
            self.engine = EngineSession(
                config,
                user_input=self.setup.user_input,
                session_artifacts=self.artifacts,
            )
            self.session_id = self.artifacts.session_id if self.artifacts else None
            self.phase = "running"
            self.log(
                f"Starting Agent: target={config.target}, workload={config.workload or '-'}, mode={config.optimization_mode.value}.",
                "system",
            )
            await self._start_engine_task()
        elif self.setup.state == SetupState.AWAITING_PREFLIGHT:
            self.phase = "preflight"
        else:
            self.phase = "awaiting_input"

    async def _start_engine_task(self) -> None:
        assert self.engine is not None
        queue = self.engine.events.subscribe()
        self._event_queue = queue
        self.event_task = asyncio.create_task(self._consume_events(queue))
        self.engine_task = asyncio.create_task(self._run_engine())
        self.status = "running"
        self._broadcast("snapshot")

    async def _consume_events(self, queue) -> None:
        while True:
            event = await queue.get()
            try:
                if event.kind == EventKind.LOG:
                    payload = event.payload
                    self.log(getattr(payload, "text", payload), getattr(payload, "role", "system"))
                elif event.kind == EventKind.STATE:
                    state = event.payload.state
                    self.state = _jsonable(state)
                    self._broadcast("snapshot")
                elif event.kind == EventKind.CONTEXT:
                    context = _jsonable(event.payload)
                    self._record_round_event(context)
                    self._broadcast("context", context)
                elif event.kind == EventKind.CACHE:
                    self._broadcast("cache", _jsonable(event.payload))
            finally:
                queue.task_done()

    async def _run_engine(self) -> None:
        assert self.engine is not None
        try:
            agent = await self.engine.prepare()
            self.session_id = agent._artifacts.session_id
            await self.engine.run()
            await self._event_queue.join()
            with self.lock:
                self.status = {"blocked": "blocked", "done": "completed"}.get(self.state.get("state"), "failed")
                self.phase = "finished"
                self.finished = time.time()
            self.log("Agent session finished.")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._fail(error)
        finally:
            self._broadcast("snapshot")

    def _fail(self, error: Exception) -> None:
        with self.lock:
            self.status = "failed"
            self.phase = "failed"
            self.error = redact_sensitive_text(f"{type(error).__name__}: {error}", (self.options.get("api_key", ""),))
            self.finished = time.time()
        self.log(self.error, "error")
        self._persist_setup_transcript()

    def _persist_setup_transcript(self) -> None:
        """Keep Init messages in the same durable transcript as Agent events."""
        if self.transcript is None or self.setup is None:
            return
        try:
            self.transcript.record("setup_state", {
                "actor": "harness",
                "state": self.setup.state.value,
                "messages": list(self.setup.transcript()),
            })
        except OSError:
            pass

    def stop(self) -> tuple[bool, str]:
        with self.lock:
            if self.status in {"completed", "failed", "blocked", "stopped"}:
                loop, shutdown = self.loop, self.shutdown
                if loop and shutdown:
                    loop.call_soon_threadsafe(shutdown.set)
                return True, "Session detached."
            if self.status not in {"running", "starting"}:
                return False, "No running session."
            self.status = "stopping"
            loop, shutdown = self.loop, self.shutdown
        if loop and shutdown:
            def request_stop():
                if self.main_task and not self.main_task.done():
                    self.main_task.cancel()
                if self.engine_task and not self.engine_task.done():
                    self.engine_task.cancel()
                if self.preflight_task and not self.preflight_task.done():
                    self.preflight_task.cancel()
                shutdown.set()
            loop.call_soon_threadsafe(request_stop)
        self.log("Stop requested by user.")
        return True, "Stop requested; the durable session will remain available for resume."

    def reset(self) -> tuple[bool, str]:
        with self.lock:
            if self.status in {"running", "starting", "stopping"}:
                return False, "Stop the current session before creating a new one."
            loop, shutdown, thread = self.loop, self.shutdown, self.thread
            if loop and shutdown:
                loop.call_soon_threadsafe(shutdown.set)
        if thread and thread.is_alive():
            thread.join(timeout=5)
            if thread.is_alive():
                return False, "会话仍在收尾，请稍后重试。"
        with self.lock:
            self.status = "idle"
            self.phase = "idle"
            self.started = self.finished = None
            self.error = None
            self.logs = []
            self.rounds = []
            self.state = {}
            self.setup = None
            self.engine = None
            self.artifacts = None
            self.transcript = None
            self.session_id = None
            self.loop = None
            self.shutdown = None
            self.thread = None
        self._broadcast("snapshot")
        return True, "Ready for a new session."

    def _record_round_event(self, payload: object) -> None:
        """Keep concise, evidence-backed strategy round summaries for the Web UI."""
        if not isinstance(payload, dict):
            return
        event = payload.get("ui_event")
        if event not in {"round_start", "round_result"}:
            return
        try:
            sequence = int(payload.get("round"))
        except (TypeError, ValueError):
            return
        with self.lock:
            if event == "round_start":
                self.rounds.append({
                    "round": sequence,
                    "purpose": payload.get("purpose") or "optimize",
                    "direction": _safe_text(payload.get("direction"), 1200),
                    "hypothesis_id": payload.get("hypothesis_id"),
                    "status": "running",
                    "started": time.time(),
                })
            else:
                current = next(
                    (item for item in reversed(self.rounds) if item.get("round") == sequence),
                    None,
                )
                if current is None:
                    current = {
                        "round": sequence,
                        "purpose": payload.get("purpose") or "optimize",
                        "direction": _safe_text(payload.get("direction"), 1200),
                    }
                    self.rounds.append(current)
                current.update({
                    "purpose": payload.get("purpose") or current.get("purpose") or "optimize",
                    "status": "accepted" if payload.get("success") else str(payload.get("outcome") or "failed"),
                    "result": _safe_text(payload.get("summary") or payload.get("description"), 1600),
                    "description": _safe_text(payload.get("description"), 1000),
                    "time_s": payload.get("time_s"),
                    "baseline_time_s": payload.get("baseline_time_s"),
                    "best_time_s": payload.get("best_time_s"),
                    "finished": time.time(),
                })
            self.rounds = self.rounds[-100:]
        self._broadcast("snapshot")


JOB: WebJob | None = None


def _sessions(project_dir: Path) -> list[dict]:
    rows = []
    for item in SessionArtifacts.list_sessions(project_dir):
        rows.append({
            "session_id": item.get("session_id"),
            "title": item.get("title"),
            "status": item.get("status"),
            "resumable": bool(item.get("resumable")),
            "active": bool(item.get("active")),
            "started_at": item.get("started_at"),
            "finished_at": item.get("finished_at"),
            "archive_dir": str(project_dir.resolve() / ".eleos" / "sessions" / str(item.get("session_id"))),
            "artifacts": item.get("artifacts", []),
            "error": item.get("error"),
        })
    return rows


STATIC_ROOT = Path(__file__).with_name("web_static")
HTML = (STATIC_ROOT / "index.html").read_text(encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "EleosWeb/1.0"

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            # Closing/reloading a browser tab can abort a keep-alive connection.
            pass

    @property
    def job(self) -> WebJob:
        return self.server.job  # type: ignore[attr-defined]

    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 1024 * 1024:
            raise ValueError("请求内容不能超过 1 MiB。")
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("请求必须是 JSON 对象。")
        return payload

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in {"/app.js", "/style.css"}:
            body = (STATIC_ROOT / parsed.path[1:]).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8" if parsed.path.endswith(".js") else "text/css; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path in {"/", "/index.html"}:
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/state":
            self._json(self.job.snapshot())
            return
        if parsed.path == "/api/config":
            self._json({
                "project_dir": str(self.job.project_dir),
                "defaults": {k: v for k, v in self.job.defaults.items() if k != "api_key"},
                "api_base": os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
                "has_environment_key": bool(os.environ.get("OPENAI_API_KEY")),
            })
            return
        if parsed.path == "/api/sessions":
            directory = parse_qs(parsed.query).get("project_dir", [str(self.job.project_dir)])[0]
            root = Path(directory).expanduser().resolve()
            if not root.is_dir():
                self._json({"error": "项目目录不存在。"}, 400)
                return
            self._json({"sessions": _sessions(root)})
            return
        if parsed.path == "/api/exploration":
            query = parse_qs(parsed.query)
            root = Path(query.get("project_dir", [str(self.job.project_dir)])[0]).expanduser().resolve()
            session = query.get("session_id", [""])[0]
            sessions = (root / ".eleos" / "sessions").resolve()
            directory = (sessions / session).resolve()
            if not session or Path(session).name != session or directory.parent != sessions:
                self._json({"error": "Invalid session ID"}, 400)
                return
            manifest = SessionArtifacts._read_json(directory / "session.json")
            if manifest.get("session_id") != session:
                self._json({"error": "Unknown session"}, 404)
                return
            saved = SessionArtifacts._read_json(directory / "checkpoint.json").get("agent", {})
            tree = saved.get("exploration")
            checkpoints = list(saved.get("flexible_accepted_ledger") or [])
            rejected = list(saved.get("flexible_rejected_ledger") or [])
            through = tree.get("legacy_through", 0) if tree else (0 if checkpoints else saved.get("hypothesis_sequence", 0))
            legacy = []
            if through:
                legacy = [{"sequence": r.sequence, "variant": r.direction, "status": r.status,
                           "outcome": r.description, "time_s": r.candidate_time_s}
                          for r in HypothesisLibrary(root).session_records(session) if r.sequence <= through]
            self._json({
                "session_id": session,
                "checkpoints": checkpoints,
                "rejected": rejected,
                "tree": tree,
                "legacy": legacy,
            })
            return
        if parsed.path == "/api/events":
            queue = self.job.subscribe()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                while True:
                    try:
                        message = queue.get(timeout=15)
                        queue.task_done()
                        payload = json.dumps(message, ensure_ascii=False)
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    except Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except ConnectionError:
                pass
            finally:
                self.job.unsubscribe(queue)
            return
        if parsed.path == "/api/artifact":
            query = parse_qs(parsed.query)
            self._serve_artifact(
                query.get("name", [""])[0],
                query.get("session_id", [""])[0] or None,
            )
            return
        self.send_error(404)

    def _serve_artifact(self, name: str, session_id: str | None = None):
        session_id = session_id or self.job.session_id
        if not session_id or not name or Path(name).name != name:
            self.send_error(404)
            return
        if name not in {
            "session.json",
            "report.md",
            "transcript.jsonl",
            "conversation.md",
            "preflight.json",
            "preflight-execution.log",
            "checkpoint.json",
        }:
            self.send_error(404)
            return
        sessions_root = (self.job.project_dir / ".eleos" / "sessions").resolve()
        path = (sessions_root / session_id / name).resolve()
        try:
            path.relative_to(sessions_root)
        except ValueError:
            self.send_error(404)
            return
        if not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        parsed = urlparse(self.path)
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            self._json({"error": "仅接受本地控制台的同源请求。"}, 403)
            return
        try:
            payload = self._body()
        except (ValueError, UnicodeDecodeError) as error:
            self._json({"error": f"Invalid JSON: {error}"}, 400)
            return
        if parsed.path == "/api/models":
            try:
                models = available_models(
                    str(payload.get("api_base") or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"),
                    str(payload.get("api_key") or os.environ.get("OPENAI_API_KEY") or ""),
                )
                self._json({"models": models})
            except ValueError as error:
                self._json({"error": str(error)}, 400)
            return
        if parsed.path == "/api/kit":
            try:
                kit = load_baseline_kit(payload.get("path", ""))
                self._json({k: v for k, v in kit.items() if k != "context"})
            except (ValueError, OSError) as error:
                self._json({"error": str(error)}, 400)
            return
        if parsed.path == "/api/pick-folder":
            try:
                selected = pick_native_folder(str(payload.get("kind") or ""))
                self._json({"path": selected, "cancelled": selected is None})
            except ValueError as error:
                self._json({"error": str(error)}, 400)
            return
        if parsed.path == "/api/start":
            def lines(name: str) -> tuple[str, ...]:
                raw = payload.get(name) or ""
                if isinstance(raw, list):
                    values = raw
                else:
                    values = str(raw).splitlines()
                return tuple(str(item).strip() for item in values if str(item).strip())

            def number(name: str, default: float, minimum: float = 0.0) -> float:
                raw = payload.get(name)
                if raw in (None, ""):
                    return default
                value = float(raw)
                if not math.isfinite(value) or value < minimum:
                    raise ValueError(f"{name} must be at least {minimum}")
                return value

            try:
                runs = number("benchmark_runs", 0)
                if isinstance(runs, float) and not runs.is_integer():
                    raise ValueError("benchmark_runs 必须为整数。")
                benchmark_runs = int(runs)
                if benchmark_runs > 20:
                    raise ValueError("benchmark_runs must be between 0 and 20")
                trial_timeout_s = number("trial_timeout_s", 0.0)
                minimum_improvement = number("minimum_improvement_percent", 0.0) / 100.0
            except (TypeError, ValueError) as error:
                self._json({"error": str(error)}, 400)
                return
            options = {
                "target": str(payload.get("target") or "").strip(),
                "workload": str(payload.get("workload") or "").strip() or None,
                "objective": str(payload.get("objective") or "").strip(),
                "mode": str(payload.get("mode") or "").strip() or None,
                "model": str(payload.get("model") or "").strip(),
                "reasoning_effort": str(payload.get("reasoning_effort") or "").strip() or None,
                "api_base": str(payload.get("api_base") or "").strip(),
                "api_key": str(payload.get("api_key") or ""),
                "resume": str(payload.get("resume") or "").strip() or None,
                "cache_enabled": True,
                "constraints": lines("constraints"),
                "initial_context": tuple(payload["initial_context"]) if isinstance(payload.get("initial_context"), list) else ((str(payload["initial_context"]),) if payload.get("initial_context") else ()),
                "plan_overrides": PlanOverrides(
                    build_commands=lines("build_commands"),
                    run_command=(str(payload.get("run_command") or "").strip() or None),
                    test_commands=lines("test_commands"),
                    artifacts=lines("artifacts"),
                    build_inputs=lines("build_inputs"),
                    reset_paths=lines("reset_paths"),
                ),
                "benchmark_runs": benchmark_runs,
                "trial_timeout_s": trial_timeout_s,
                "minimum_improvement": minimum_improvement,
            }
            if not options["model"]:
                self._json({"error": "请在连接设置中选择或填写模型。"}, 400)
                return
            if options["mode"] not in {None, "runtime", "build"}:
                self._json({"error": "mode must be runtime, build, or empty."}, 400)
                return
            try:
                root = Path(str(payload.get("project_dir") or self.job.project_dir)).expanduser().resolve()
                if not root.is_dir():
                    raise ValueError("项目目录不存在，请选择待优化的源代码目录。")
                options["project_dir"] = str(root)
                if payload.get("kit_path") and not options["resume"]:
                    kit = load_baseline_kit(payload["kit_path"])
                    options["initial_context"] = (kit["context"], *options["initial_context"])
                    options["kit_path"] = kit["path"]
                if not options["resume"] and not options["objective"] and not options.get("kit_path"):
                    raise ValueError("请导入优化包，或填写任务目标。")
            except (ValueError, OSError) as error:
                self._json({"error": str(error)}, 400)
                return
            ok, message = self.job.start(options)
            self._json({"message": message}, 200 if ok else 409)
            return
        if parsed.path == "/api/stop":
            ok, message = self.job.stop()
            self._json({"message": message}, 200 if ok else 409)
            return
        if parsed.path == "/api/reset":
            ok, message = self.job.reset()
            self._json({"message": message, "state": self.job.snapshot()}, 200 if ok else 409)
            return
        if parsed.path in {"/api/input", "/api/observer", "/api/continue", "/api/finish", "/api/reject"}:
            text = str(payload.get("text") or "").strip()
            if parsed.path == "/api/continue":
                text = "/continue"
            if parsed.path in {"/api/finish", "/api/reject"} and not text:
                text = ""
            if not text and parsed.path in {"/api/input", "/api/observer"}:
                self._json({"error": "Message cannot be empty."}, 400)
                return
            if not self.job.loop:
                self._json({"error": "No active session."}, 409)
                return
            if parsed.path == "/api/observer":
                future = asyncio.run_coroutine_threadsafe(self._observer(text), self.job.loop)
            elif parsed.path == "/api/finish":
                future = asyncio.run_coroutine_threadsafe(self._finish(text), self.job.loop)
            elif parsed.path == "/api/reject":
                future = asyncio.run_coroutine_threadsafe(self._reject(text), self.job.loop)
            else:
                future = asyncio.run_coroutine_threadsafe(self.job.submit_input(text), self.job.loop)
            try:
                future.result(timeout=0.25)
            except TimeoutError:
                pass
            except Exception:
                self._json({"error": "当前会话无法执行该操作，请查看运行状态。"}, 409)
                return
            self._json({"queued": True})
            return
        self.send_error(404)

    async def _observer(self, text: str):
        if not self.job.engine:
            self.job.log("Observer is available after init creates a session.", "system")
            return
        self.job.log(text, "observer_user")
        try:
            await self.job.engine.ask_observer(text)
        except Exception as error:
            self.job.log(f"Observer query failed: {error}", "observer_error")

    async def _finish(self, reason: str):
        if not self.job.engine:
            self.job.log("No Agent session is active.", "system")
            return
        direction = await self.job.engine.request_finish(reason)
        self.job.log(
            "Finish requested; the Agent will keep the last accepted baseline."
            + (f" Current direction: {direction[:160]}" if direction else ""),
            "system",
        )

    async def _reject(self, reason: str):
        if not self.job.engine:
            self.job.log("No Agent session is active.", "system")
            return
        direction = await self.job.engine.reject_current_direction(reason)
        self.job.log(
            "Direction rejected." + (f" {direction[:160]}" if direction else " No active direction."),
            "system",
        )

    def log_message(self, *_args):
        return


def serve(project_dir: Path, host="127.0.0.1", port=8765, defaults=None) -> None:
    global JOB
    JOB = WebJob(project_dir, defaults)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.job = JOB  # type: ignore[attr-defined]
    print(f"Eleos Web UI: http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        JOB.stop()
        if JOB.thread and JOB.thread.is_alive():
            JOB.thread.join(timeout=10)
        server.server_close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Eleos local web console")
    parser.add_argument("project_dir", nargs="?", default=".")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    project_dir = Path(args.project_dir).resolve()
    if not project_dir.is_dir():
        parser.error(f"{project_dir} is not a directory")
    serve(project_dir, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
