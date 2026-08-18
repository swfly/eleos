"""Textual app composition — main application entry point."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path

# Prevent litellm from fetching remote model cost map (causes SSL timeouts in China)
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from textual.app import App, ComposeResult, ScreenStackError  # noqa: E402
from textual.containers import Horizontal
from textual.css.query import NoMatches

from eleos.engine.events import EngineEvent, EventKind
from eleos.engine.session import EngineSession
from eleos.engine.setup import SetupAssistant, SetupProgress, SetupState
from eleos.core.session_artifacts import SessionArtifacts
from eleos.core.user_input import UserInputMailbox  # noqa: E402
from eleos.projects import OptimizationMode, PlanOverrides
from eleos.ui.context_pane import ContextPane
from eleos.ui.dashboard import Dashboard
from eleos.ui.dialog import DialogSubmit, DialogZone, ObserverSubmit, ObserverZone
from eleos.ui.session_picker import SessionPicker, _NEW_SESSION, _QUIT


class EleosApp(App):
    """Main Textual application — split pane TUI.

    Launches with just a project directory. The agent collects target, workload,
    and optimization or repair objective conversationally through the dialog zone.
    Press F2 to toggle the LLM context inspector.
    """

    CSS = """
    #main-layout {
        width: 100%;
        height: 100%;
    }
    """

    TITLE = "Eleos — AI Optimizing Compiler"
    BINDINGS = [
        ("f2", "toggle_context", "Context"),
        ("pageup", "scroll_log_page_up", "Log up"),
        ("pagedown", "scroll_log_page_down", "Log down"),
        ("ctrl+pageup", "scroll_observer_page_up", "Observer up"),
        ("ctrl+pagedown", "scroll_observer_page_down", "Observer down"),
        ("q", "quit", "Quit"),
        ("ctrl+c", "quit", "Quit"),
    ]

    def __init__(
        self,
        project_dir: Path,
        model: str = "gpt-4o-mini",
        observer_model: str | None = None,
        reasoning_effort: str | None = None,
        observer_reasoning_effort: str | None = None,
        cache_enabled: bool = True,
        plan_overrides: PlanOverrides | None = None,
        benchmark_runs: int = 0,
        minimum_improvement: float = 0.01,
        trial_timeout_s: float = 0.0,
        optimization_mode: OptimizationMode | None = None,
        constraints: tuple[str, ...] = (),
        initial_context: tuple[str, ...] = (),
        resume_session: str | None = None,
    ) -> None:
        super().__init__()
        self._project_dir = project_dir
        self._model = model
        self._observer_model = observer_model or model
        self._reasoning_effort = reasoning_effort
        self._observer_reasoning_effort = (
            observer_reasoning_effort
            if observer_reasoning_effort is not None
            else reasoning_effort
        )
        self._cache_enabled = cache_enabled
        self._plan_overrides = plan_overrides or PlanOverrides()
        self._benchmark_runs = benchmark_runs
        self._minimum_improvement = minimum_improvement
        self._trial_timeout_s = trial_timeout_s
        self._constraints = constraints
        self._initial_context = initial_context
        self._resume_session = resume_session
        self._engine: EngineSession | None = None
        self._user_input = UserInputMailbox()
        self._setup = (
            None
            if resume_session is not None
            else SetupAssistant(
                project_dir,
                model=model,
                reasoning_effort=reasoning_effort,
                cache_enabled=cache_enabled,
                plan_overrides=self._plan_overrides,
                optimization_mode=optimization_mode,
                constraints=constraints,
                initial_context=initial_context,
                progress_callback=self._show_setup_progress,
                user_input=self._user_input,
            )
        )

    def compose(self) -> ComposeResult:
        log_dir = self._project_dir / ".eleos"
        with Horizontal(id="main-layout"):
            yield DialogZone(log_dir=log_dir, id="dialog")
            yield ObserverZone(log_dir=log_dir, id="observer")
            yield Dashboard(id="dashboard")
            yield ContextPane(id="context")

    def _observer_zone(self) -> ObserverZone | None:
        """Return the mounted Observer pane across startup and shutdown boundaries."""
        try:
            return self.query_one("#observer", ObserverZone)
        except (NoMatches, ScreenStackError):
            return None

    def action_toggle_context(self) -> None:
        """Toggle the LLM context inspector pane."""
        context = self.query_one("#context", ContextPane)
        context.toggle()

    def action_scroll_log_page_up(self) -> None:
        """Scroll the session log while the input remains focused."""
        self.query_one("#dialog", DialogZone).scroll_log_up(page=True)

    def action_scroll_log_page_down(self) -> None:
        """Scroll the session log while the input remains focused."""
        self.query_one("#dialog", DialogZone).scroll_log_down(page=True)

    def action_scroll_observer_page_up(self) -> None:
        """Scroll the Observer conversation while either input remains focused."""
        self.query_one("#observer", ObserverZone).scroll_log_up(page=True)

    def action_scroll_observer_page_down(self) -> None:
        """Scroll the Observer conversation while either input remains focused."""
        self.query_one("#observer", ObserverZone).scroll_log_down(page=True)

    def on_mount(self) -> None:
        """Choose an archive when useful, then start the selected workflow."""
        if self._resume_session is not None:
            self._start_conversation()
            return
        sessions = SessionArtifacts.list_sessions(self._project_dir)
        if any(item.get("resumable") for item in sessions):
            self.push_screen(SessionPicker(sessions), self._session_selected)
            return
        self._start_conversation()

    def _start_conversation(self) -> None:
        self._log_task = asyncio.create_task(self._conversation_loop())

    def _session_selected(self, selection: str | None) -> None:
        if selection in {None, _QUIT}:
            self.exit()
            return
        if selection != _NEW_SESSION:
            self._resume_session = selection
            self._setup = None
        self._start_conversation()

    async def _conversation_loop(self) -> None:
        """LLM-driven conversational setup, then hand off to agent loop."""
        dialog = self.query_one("#dialog", DialogZone)

        try:
            await self._setup_and_run(dialog)
        except Exception as e:
            import traceback
            dialog.post_log(f"Error: {e}\n{traceback.format_exc()}", role="error")

    async def _setup_and_run(self, dialog: DialogZone) -> None:
        dialog.post_log(f"Project: {self._project_dir}", role="system")

        if self._resume_session is not None:
            self._engine = EngineSession.from_archive(
                self._project_dir,
                self._resume_session,
                user_input=self._user_input,
            )
            dialog.post_log(
                f"Resuming session {self._engine._session_artifacts.session_id} "
                "from its last safe checkpoint.",
                role="system",
            )
            self._event_queue = self._engine.events.subscribe()
            self._event_task = asyncio.create_task(self._consume_events())
            self._engine_task = asyncio.create_task(self._run_engine())
            return

        assert self._setup is not None
        reply = await self._setup.start()
        dialog.post_log(reply.text, role="agent")

        # Proposals run preflight automatically; failures return to init.
        while reply.config is None:
            if self._setup.state == SetupState.AWAITING_PREFLIGHT:
                reply = await self._setup.run_preflight()
                if reply.config is None and reply.text:
                    dialog.post_log(reply.text, role="agent")
                continue
            await self._user_input.wait()
            reply = await self._setup.respond("")
            dialog.post_log(reply.text, role="agent")

        config = reply.config
        assert config is not None
        config = replace(
            config,
            observer_model=self._observer_model,
            reasoning_effort=self._reasoning_effort,
            observer_reasoning_effort=self._observer_reasoning_effort,
            cache_enabled=self._cache_enabled,
            plan_overrides=self._plan_overrides,
            benchmark_runs=self._benchmark_runs,
            minimum_improvement=self._minimum_improvement,
            trial_timeout_s=self._trial_timeout_s,
            constraints=tuple(dict.fromkeys((
                *config.constraints,
                *self._constraints,
            ))),
        )
        dialog.post_log(
            f"\nStarting: target={config.target}, workload={config.workload}, "
            f"objective={config.objective}, mode={config.optimization_mode.value}, "
            f"constraints={len(config.constraints)}",
            role="system",
        )
        self._engine = EngineSession(config, user_input=self._user_input)
        self._event_queue = self._engine.events.subscribe()
        self._event_task = asyncio.create_task(self._consume_events())
        self._engine_task = asyncio.create_task(self._run_engine())

    def _show_setup_progress(self, progress: SetupProgress) -> None:
        """Make every potentially slow init operation visible in the TUI."""
        try:
            dialog = self.query_one("#dialog", DialogZone)
        except Exception:
            return

        if progress.kind == "inventory_start":
            text = "Init: scanning a bounded repository map..."
        elif progress.kind == "inventory_complete":
            text = (
                f"Init: repository map ready in {progress.elapsed_s:.1f}s "
                f"({progress.result_chars} characters)."
            )
        elif progress.kind == "llm_request":
            text = (
                f"Init: LLM request {progress.request_sequence} started "
                f"({progress.phase})..."
            )
        elif progress.kind == "provider_post_started":
            text = (
                f"Init: submitting provider POST for LLM request "
                f"{progress.request_sequence} (attempt {progress.result_chars})..."
            )
        elif progress.kind == "provider_post_completed":
            suffix = (
                "; waiting for the first stream chunk..."
                if progress.result_preview == "stream" else "."
            )
            text = (
                f"Init: provider POST returned a {progress.result_preview} in "
                f"{progress.elapsed_s:.2f}s (attempt {progress.result_chars})"
                f"{suffix}"
            )
        elif progress.kind == "provider_stream_started":
            text = (
                f"Init: provider stream delivered its first chunk in "
                f"{progress.elapsed_s:.2f}s total (POST {progress.post_elapsed_s:.2f}s, "
                f"stream wait {progress.stream_elapsed_s:.2f}s; attempt "
                f"{progress.result_chars})."
            )
        elif progress.kind == "llm_response":
            usage = progress.usage or {}
            token_text = (
                f", {usage['total_tokens']} tokens"
                if "total_tokens" in usage else ""
            )
            cache_text = ", local cache hit" if progress.cache_hit else ""
            text = (
                f"Init: LLM request {progress.request_sequence} returned "
                f"{progress.tool_count} tool call(s) in {progress.elapsed_s:.1f}s"
                f"{token_text}{cache_text}."
            )
        elif progress.kind == "tool_call":
            arguments = json.dumps(
                progress.arguments or {}, ensure_ascii=False, separators=(",", ":")
            )
            if len(arguments) > 180:
                arguments = arguments[:177] + "..."
            text = f"Init: tool {progress.tool_name} {arguments}"
        elif progress.kind == "tool_result":
            if progress.result_preview:
                text = (
                    f"Init: tool {progress.tool_name} result "
                    f"({progress.result_chars} characters):\n"
                    f"{progress.result_preview}"
                )
            else:
                text = (
                    f"Init: tool {progress.tool_name} returned "
                    f"{progress.result_chars} characters."
                )
        elif progress.kind == "preflight_start":
            text = "Init: running measurement and validation preflight..."
        elif progress.kind == "preflight_complete":
            text = f"Init: contract preflight passed in {progress.elapsed_s:.1f}s."
        elif progress.kind == "preflight_error":
            text = f"Init: contract preflight failed after {progress.elapsed_s:.1f}s."
        elif progress.kind == "provider_reconnect":
            text = (
                f"Init: provider disconnected; reconnecting in "
                f"{progress.elapsed_s:.1f}s ({progress.result_preview})."
            )
        elif progress.kind == "provider_paused":
            attempt_word = "attempt" if progress.result_chars == 1 else "attempts"
            detail = (
                f":\n{progress.result_preview}"
                if progress.result_preview else ""
            )
            text = (
                f"Init: provider request paused after {progress.result_chars} "
                f"{attempt_word}{detail}\nEnter any message to retry."
            )
        else:
            return
        dialog.post_log(text, role="system")

    async def _run_engine(self) -> None:
        """Run the engine, catching errors at the presentation boundary."""
        assert self._engine is not None
        try:
            await self._engine.run()
        except Exception as e:
            dialog = self.query_one("#dialog", DialogZone)
            dialog.post_log(f"Engine error: {e}", role="error")

    async def _consume_events(self) -> None:
        """Render the engine's transport-neutral event stream."""
        dialog = self.query_one("#dialog", DialogZone)
        observer = self.query_one("#observer", ObserverZone)
        dashboard = self.query_one("#dashboard", Dashboard)
        context = self.query_one("#context", ContextPane)
        while True:
            event: EngineEvent = await self._event_queue.get()
            if event.kind == EventKind.LOG:
                if event.payload.role == "observer":
                    observer.post_log(event.payload.text, role="observer")
                else:
                    dialog.post_log(event.payload.text, role=event.payload.role)
                    dashboard.update_log(event.payload.text, role=event.payload.role)
            elif event.kind == EventKind.STATE:
                dashboard.update_state(event.payload.state)
            elif event.kind == EventKind.CONTEXT:
                context.show_context(
                    event.payload["prompt"], event.payload["response"]
                )

    def on_dialog_submit(self, event: DialogSubmit) -> None:
        """Queue ordinary input session-wide; keep explicit controls separate."""
        if event.value.lower() in ("quit", "exit", "/quit", "/exit"):
            self.exit()
            return

        if self._engine is not None and (
            event.value.lower() == "/reject"
            or event.value.lower().startswith("/reject ")
        ):
            if self.is_mounted:
                self.query_one("#dialog", DialogZone).post_log(
                    event.value, role="user"
                )
            reason = event.value[len("/reject"):].strip()
            asyncio.create_task(self._reject_direction(reason))
            return

        if self._engine is not None and (
            event.value.lower() == "/finish"
            or event.value.lower().startswith("/finish ")
        ):
            if self.is_mounted:
                self.query_one("#dialog", DialogZone).post_log(
                    event.value, role="user"
                )
            reason = event.value[len("/finish"):].strip()
            asyncio.create_task(self._finish_session(reason))
            return

        if event.value.lower() == "/ask" or event.value.lower().startswith("/ask "):
            question = event.value[len("/ask"):].strip()
            observer = self._observer_zone()
            if self._engine is None:
                if observer is not None:
                    observer.post_log(
                        "Observer is available after init has created the session.",
                        role="system",
                    )
            elif not question:
                if observer is not None:
                    observer.post_log(
                        "Enter a question in this panel, or use /ask <question>.",
                        role="system",
                    )
            else:
                if observer is not None:
                    observer.post_log(question, role="user")
                asyncio.create_task(self._ask_observer(question))
            return

        self.query_one("#dialog", DialogZone).post_log(event.value, role="user")

        # Provider pauses are an explicit UI state.  Accept the natural-language
        # command as well as the slash form, without adding it to the next prompt.
        if self._engine is not None and event.value.casefold() in {
            "/continue", "continue", "继续"
        }:
            asyncio.create_task(self._resume_provider())
            return

        self._user_input.put(event.value)
        self.query_one("#dialog", DialogZone).post_log(
            "Context queued for the next LLM request.", role="system"
        )

    def on_observer_submit(self, event: ObserverSubmit) -> None:
        """Route the Observer input directly to the read-only Observer LLM."""
        observer = self.query_one("#observer", ObserverZone)
        if self._engine is None:
            observer.post_log(
                "Observer is available after init has created the session.",
                role="system",
            )
            return
        asyncio.create_task(self._ask_observer(event.value))

    async def _ask_observer(self, question: str) -> None:
        assert self._engine is not None
        try:
            await self._engine.ask_observer(question)
        except Exception as error:
            self.query_one("#observer", ObserverZone).post_log(
                f"Observer query failed: {error}", role="error"
            )

    async def _reject_direction(self, reason: str) -> None:
        assert self._engine is not None
        direction = await self._engine.reject_current_direction(reason)
        dialog = self.query_one("#dialog", DialogZone)
        if direction is None:
            dialog.post_log("No branch direction is currently active.", role="system")
            return
        dialog.post_log(
            f"Rejecting current direction: {direction[:160]}", role="system"
        )

    async def _finish_session(self, reason: str) -> None:
        assert self._engine is not None
        direction = await self._engine.request_finish(reason)
        dialog = self.query_one("#dialog", DialogZone)
        detail = (
            f" Current direction will be rolled back: {direction[:160]}"
            if direction else ""
        )
        dialog.post_log(
            "Finish requested. Eleos will keep the last accepted source baseline "
            f"and generate the final report.{detail}",
            role="system",
        )

    async def _resume_provider(self) -> None:
        assert self._engine is not None
        resumed = await self._engine.resume_provider()
        self.query_one("#dialog", DialogZone).post_log(
            "Retrying the paused provider request."
            if resumed else "No provider request is currently paused.",
            role="system",
        )
