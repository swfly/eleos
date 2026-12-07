"""CLI entry point for Eleos."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

_MAX_CONTEXT_BYTES = 512 * 1024


def _nonempty_argument(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise argparse.ArgumentTypeError("value cannot be empty")
    return normalized


def _read_context_files(paths: list[str]) -> tuple[str, ...]:
    """Read bounded UTF-8 workflow documents supplied explicitly by the user."""
    documents: list[str] = []
    total_bytes = 0
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        try:
            data = path.read_bytes()
        except OSError as error:
            raise ValueError(f"cannot read context file {raw_path!r}: {error}") from error
        total_bytes += len(data)
        if total_bytes > _MAX_CONTEXT_BYTES:
            raise ValueError(
                f"context files exceed the {_MAX_CONTEXT_BYTES // 1024} KiB total limit"
            )
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"context file {raw_path!r} is not valid UTF-8"
            ) from error
        if not content.strip():
            raise ValueError(f"context file {raw_path!r} is empty")
        documents.append(f"Source: {path}\n\n{content.strip()}")
    return tuple(documents)


def main() -> None:
    """Parse arguments and launch Eleos (TUI or headless)."""
    parser = argparse.ArgumentParser(
        prog="eleos",
        description="Eleos — AI-Driven Optimizing Compiler",
    )
    parser.add_argument(
        "project_dir",
        nargs="?",
        default=".",
        help="Path to the project directory (default: current directory)",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="LLM model to use via litellm (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--observer-model",
        default=None,
        help="LLM model for read-only session explanations (default: --model)",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=_nonempty_argument,
        default=None,
        metavar="EFFORT",
        help=(
            "Reasoning effort passed to the Worker model provider "
            "(for example: low, high, xhigh, or max)"
        ),
    )
    parser.add_argument(
        "--observer-reasoning-effort",
        type=_nonempty_argument,
        default=None,
        metavar="EFFORT",
        help="Observer reasoning effort (default: --reasoning-effort)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without TUI — prints agent output to stdout (useful for testing/CI)",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="In a fresh headless session, save the initialized baseline and exit before strategy; continue with --resume SESSION_ID",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Run the local browser console instead of the Textual TUI",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Use the legacy Textual interface instead of the default Web console",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Web console bind address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Web console port (default: 8765)",
    )
    parser.add_argument(
        "--target",
        help=(
            "Optional target/workflow hint for init; inferred from the objective and "
            "project when omitted"
        ),
    )
    parser.add_argument(
        "--workload",
        default=None,
        help="Workload argument to pass to the target program",
    )
    parser.add_argument(
        "--objective",
        default="2x speedup",
        help="Performance target or desired repair outcome (default: '2x speedup')",
    )
    parser.add_argument(
        "--mode",
        choices=("runtime", "build"),
        default=None,
        help=(
            "Optional human-facing category hint for init; inferred from the "
            "executable contract when omitted"
        ),
    )
    parser.add_argument(
        "--constraint",
        action="append",
        default=[],
        help=(
            "Binding optimization constraint supplied to every agent phase "
            "(repeatable, e.g. --constraint 'do not change public ABI')"
        ),
    )
    parser.add_argument(
        "--context-file",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "UTF-8 workflow/background document for init (repeatable; explicit "
            "requirements are distilled into the validated session contract)"
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent build, profile, and exact LLM response caches",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print autonomous project inventory and exit",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="List durable session archives and whether each can be resumed",
    )
    parser.add_argument(
        "--resume",
        metavar="SESSION_ID",
        help="Resume a selected archived session ID (or use 'latest')",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache-status",
        action="store_true",
        help="Print persistent cache entry counts and disk usage, then exit",
    )
    cache_group.add_argument(
        "--clear-cache",
        nargs="?",
        const="*",
        metavar="NAMESPACE",
        help="Clear all cache entries, or only the given namespace, then exit",
    )
    cache_group.add_argument(
        "--prune-cache",
        action="store_true",
        help="Prune cache entries by age and total size, then exit",
    )
    cache_group.add_argument(
        "--restore-status",
        action="store_true",
        help="List interrupted artifact restore transactions, then exit",
    )
    cache_group.add_argument(
        "--recover-restores",
        action="store_true",
        help="Safely recover interrupted artifact restores, then exit",
    )
    parser.add_argument(
        "--cache-max-mb",
        type=float,
        default=1024.0,
        help="Maximum cache size for --prune-cache (default: 1024 MiB)",
    )
    parser.add_argument(
        "--cache-max-age-days",
        type=float,
        default=30.0,
        help="Maximum entry age for --prune-cache (default: 30 days)",
    )
    parser.add_argument(
        "--cache-namespace",
        help="Limit --prune-cache to one namespace",
    )
    parser.add_argument(
        "--build-command",
        action="append",
        default=[],
        help="Override/add a build command as shell-style argv (repeatable, no implicit shell)",
    )
    parser.add_argument(
        "--run-command",
        help="Override target execution command (no implicit shell)",
    )
    parser.add_argument(
        "--test-command",
        action="append",
        default=[],
        help="Override/add a correctness test command (repeatable, no implicit shell)",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Expected build artifact relative to project root (repeatable)",
    )
    parser.add_argument(
        "--build-input",
        action="append",
        default=[],
        help="Build-input path or glob used for cache invalidation (repeatable)",
    )
    parser.add_argument(
        "--reset-path",
        action="append",
        default=[],
        help=(
            "Require an exact per-sample reset path in the LLM-authored measurement "
            "plan (repeatable; must be under .eleos/build or .eleos/measurements)"
        ),
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=0,
        help="Timing samples per accepted candidate (0 selects 3/5/10 automatically)",
    )
    parser.add_argument(
        "--trial-timeout-s",
        type=float,
        default=0.0,
        help=(
            "Candidate non-preparation command timeout cap in seconds "
            "(0 selects max(300s, 3x baseline); default: 0)"
        ),
    )
    parser.add_argument(
        "--min-improvement-percent",
        type=float,
        default=0.0,
        help="Minimum relative speed improvement to accept (default: 0%%; noise is checked from repeated samples)",
    )
    parser.add_argument(
        "--flexible",
        action="store_true",
        help="Use the streamlined single-loop engineering workflow (preserves all mechanical verification and rollback)",
    )

    args = parser.parse_args()
    if args.baseline_only and (not args.headless or args.resume or args.web or args.tui):
        parser.error("--baseline-only requires a new --headless session")
    if args.web and args.tui:
        parser.error("--web and --tui are mutually exclusive")
    utility_requested = bool(
        args.list_sessions
        or args.inspect
        or args.cache_status
        or args.clear_cache is not None
        or args.prune_cache
        or args.restore_status
        or args.recover_restores
    )
    if not args.headless and not args.tui and not utility_requested:
        args.web = True

    project_dir = Path(args.project_dir).resolve()
    if not project_dir.is_dir():
        print(f"Error: {project_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    if args.web:
        from eleos.web import serve

        serve(
            project_dir,
            host=args.host,
            port=args.port,
            defaults={
                "model": args.model,
                "observer_model": args.observer_model,
                "reasoning_effort": args.reasoning_effort,
                "target": args.target,
                "workload": args.workload,
                "objective": args.objective,
                "mode": args.mode,
                "resume": args.resume,
            },
        )
        return

    if args.list_sessions:
        from eleos.core.session_artifacts import SessionArtifacts

        sessions = SessionArtifacts.list_sessions(project_dir)
        print(json.dumps({"sessions": sessions}, indent=2, ensure_ascii=False))
        return

    if args.resume:
        if args.headless:
            try:
                asyncio.run(_run_resumed_headless(project_dir, args.resume))
            except KeyboardInterrupt:
                print("\nInterrupted.", file=sys.stderr)
        else:
            from eleos.app import EleosApp

            EleosApp(project_dir=project_dir, resume_session=args.resume).run()
        return

    if (
        args.cache_status
        or args.clear_cache is not None
        or args.prune_cache
        or args.restore_status
        or args.recover_restores
    ):
        from dataclasses import asdict
        from eleos.cache import (
            ArtifactBundleError,
            ArtifactBundleStore,
            PersistentCache,
        )

        cache = PersistentCache(project_dir / ".eleos" / "cache")
        if args.cache_status:
            print(json.dumps(cache.summary(), indent=2))
        elif args.clear_cache is not None:
            namespace = None if args.clear_cache == "*" else args.clear_cache
            print(json.dumps(asdict(cache.clear(namespace)), indent=2))
        elif args.prune_cache:
            if args.cache_max_mb < 0 or args.cache_max_age_days < 0:
                parser.error("cache pruning limits must be non-negative")
            print(json.dumps(asdict(cache.prune(
                max_bytes=int(args.cache_max_mb * 1024 * 1024),
                max_age_s=args.cache_max_age_days * 86400,
                namespace=args.cache_namespace,
            )), indent=2))
        else:
            bundles = ArtifactBundleStore(project_dir, cache)
            if args.restore_status:
                print(json.dumps({
                    "transactions": [
                        asdict(status)
                        for status in bundles.list_incomplete_restores()
                    ],
                }, indent=2))
            else:
                try:
                    recovered = bundles.recover_all_coordinated()
                except ArtifactBundleError as error:
                    print(json.dumps({
                        "error": str(error),
                        "transactions": [
                            asdict(status)
                            for status in bundles.list_incomplete_restores()
                        ],
                    }, indent=2), file=sys.stderr)
                    sys.exit(2)
                print(json.dumps({
                    "recovered": recovered,
                    "transactions": [
                        asdict(status)
                        for status in bundles.list_incomplete_restores()
                    ],
                }, indent=2))
        return

    if args.inspect:
        from eleos.projects import ProjectInventory

        print(ProjectInventory(project_dir).inventory())
        return

    from eleos.projects import OptimizationMode, PlanOverrides
    from eleos.core.constraints import normalize_constraints

    plan_overrides = PlanOverrides(
        build_commands=tuple(args.build_command),
        run_command=args.run_command,
        test_commands=tuple(args.test_command),
        artifacts=tuple(args.artifact),
        build_inputs=tuple(args.build_input),
        reset_paths=tuple(args.reset_path),
    )
    if args.benchmark_runs < 0:
        parser.error("--benchmark-runs must be non-negative")
    if args.trial_timeout_s < 0:
        parser.error("--trial-timeout-s must be non-negative")
    if args.min_improvement_percent < 0:
        parser.error("--min-improvement-percent must be non-negative")
    minimum_improvement = args.min_improvement_percent / 100.0
    requested_mode = OptimizationMode(args.mode) if args.mode else None
    constraints = normalize_constraints(args.constraint)
    try:
        initial_context = _read_context_files(args.context_file)
    except ValueError as error:
        parser.error(str(error))

    if args.headless:
        try:
            asyncio.run(_run_headless(
                project_dir=project_dir,
                target=args.target,
                workload=args.workload,
                objective=args.objective,
                model=args.model,
                observer_model=args.observer_model or args.model,
                reasoning_effort=args.reasoning_effort,
                observer_reasoning_effort=(
                    args.observer_reasoning_effort
                    if args.observer_reasoning_effort is not None
                    else args.reasoning_effort
                ),
                cache_enabled=not args.no_cache,
                plan_overrides=plan_overrides,
                benchmark_runs=args.benchmark_runs,
                minimum_improvement=minimum_improvement,
                trial_timeout_s=args.trial_timeout_s,
                optimization_mode=requested_mode,
                constraints=constraints,
                initial_context=initial_context,
                baseline_only=args.baseline_only,
                flexible_exploration=args.flexible,
            ))
        except KeyboardInterrupt:
            print("\nInterrupted.", file=sys.stderr)
    else:
        from eleos.app import EleosApp

        app = EleosApp(
            project_dir=project_dir,
            model=args.model,
            observer_model=args.observer_model or args.model,
            reasoning_effort=args.reasoning_effort,
            observer_reasoning_effort=(
                args.observer_reasoning_effort
                if args.observer_reasoning_effort is not None
                else args.reasoning_effort
            ),
            cache_enabled=not args.no_cache,
            plan_overrides=plan_overrides,
            benchmark_runs=args.benchmark_runs,
            minimum_improvement=minimum_improvement,
            trial_timeout_s=args.trial_timeout_s,
            optimization_mode=requested_mode,
            constraints=constraints,
            initial_context=initial_context,
        )
        app.run()


async def _run_headless(
    project_dir: Path,
    target: str | None,
    workload: str | None,
    objective: str,
    model: str,
    observer_model: str | None = None,
    reasoning_effort: str | None = None,
    observer_reasoning_effort: str | None = None,
    cache_enabled: bool = True,
    plan_overrides=None,
    benchmark_runs: int = 0,
    minimum_improvement: float = 0.0,
    trial_timeout_s: float = 0.0,
    optimization_mode=None,
    constraints: tuple[str, ...] = (),
    initial_context: tuple[str, ...] = (),
    baseline_only: bool = False,
    flexible_exploration: bool = False,
) -> None:
    """Run the agent without TUI — log everything to stdout."""
    from eleos.engine.events import EventKind
    from dataclasses import replace
    from eleos.engine.session import EngineSession
    from eleos.engine.setup import SetupAssistant, SetupProgress, SetupState
    from eleos.projects import OptimizationMode, PlanOverrides

    resolved_overrides = plan_overrides or PlanOverrides()
    print(
        f"   init: inspecting {project_dir} and constructing a session contract "
        f"with {model}...",
        flush=True,
    )
    def show_setup_progress(progress: SetupProgress) -> None:
        if progress.kind == "llm_request":
            print(
                f"   init: LLM request {progress.request_sequence} started "
                f"({progress.phase})...",
                flush=True,
            )
        elif progress.kind == "provider_post_started":
            print(
                f"   init: submitting provider POST for LLM request "
                f"{progress.request_sequence} (attempt {progress.result_chars})...",
                flush=True,
            )
        elif progress.kind == "provider_post_completed":
            suffix = (
                "; waiting for the first stream chunk..."
                if progress.result_preview == "stream" else "."
            )
            print(
                f"   init: provider POST returned a {progress.result_preview} in "
                f"{progress.elapsed_s:.2f}s (attempt {progress.result_chars})"
                f"{suffix}",
                flush=True,
            )
        elif progress.kind == "provider_stream_started":
            print(
                f"   init: provider stream delivered its first chunk in "
                f"{progress.elapsed_s:.2f}s total (POST "
                f"{progress.post_elapsed_s:.2f}s, stream wait "
                f"{progress.stream_elapsed_s:.2f}s; attempt "
                f"{progress.result_chars})",
                flush=True,
            )
        elif progress.kind == "llm_response":
            usage = progress.usage or {}
            tokens = usage.get("total_tokens")
            token_text = f", {tokens} tokens" if tokens is not None else ""
            cache_text = ", local cache hit" if progress.cache_hit else ""
            print(
                f"   init: LLM request {progress.request_sequence} returned "
                f"{progress.tool_count} tool call(s) in {progress.elapsed_s:.1f}s"
                f"{token_text}{cache_text}",
                flush=True,
            )
        elif progress.kind == "tool_call":
            rendered = json.dumps(
                progress.arguments or {}, ensure_ascii=False, separators=(",", ":")
            )
            if len(rendered) > 240:
                rendered = rendered[:237] + "..."
            print(
                f"   init: tool {progress.tool_name} {rendered}",
                flush=True,
            )
        elif progress.kind == "tool_result":
            if progress.result_preview:
                print(
                    f"   init: tool {progress.tool_name} result "
                    f"({progress.result_chars} chars):\n"
                    f"{progress.result_preview}",
                    flush=True,
                )
            else:
                print(
                    f"   init: tool {progress.tool_name} returned "
                    f"{progress.result_chars} chars",
                    flush=True,
                )
        elif progress.kind == "preflight_start":
            print(
                "   init: running the contract's measurement and validation "
                "preflight...",
                flush=True,
            )
        elif progress.kind == "preflight_complete":
            print(
                f"   init: contract preflight passed in {progress.elapsed_s:.1f}s",
                flush=True,
            )
        elif progress.kind == "preflight_error":
            print(
                f"   init: contract preflight failed after {progress.elapsed_s:.1f}s",
                flush=True,
            )
        elif progress.kind == "provider_reconnect":
            print(
                f"   init: provider disconnected; reconnecting in "
                f"{progress.elapsed_s:.1f}s ({progress.result_preview})",
                flush=True,
            )
        elif progress.kind == "provider_paused":
            attempt_word = "attempt" if progress.result_chars == 1 else "attempts"
            detail = (
                f":\n{progress.result_preview}"
                if progress.result_preview else ""
            )
            print(
                f"   init: provider request paused after {progress.result_chars} "
                f"{attempt_word}{detail}",
                flush=True,
            )

    setup = SetupAssistant(
        project_dir,
        model=model,
        reasoning_effort=reasoning_effort,
        cache_enabled=cache_enabled,
        plan_overrides=resolved_overrides,
        optimization_mode=optimization_mode,
        constraints=constraints,
        initial_context=initial_context,
        progress_callback=show_setup_progress,
    )

    async def setup_respond(text: str):
        task = asyncio.create_task(setup.respond(text))
        elapsed_s = 0
        while True:
            done, _pending = await asyncio.wait({task}, timeout=15)
            if task in done:
                return await task
            elapsed_s += 15
            print(
                f"   init: setup is still running "
                f"({elapsed_s}s)...",
                flush=True,
            )

    request = (
        "Configure this non-interactive improvement session. Determine whether the "
        "user objective requires performance optimization or repair of a reproducible "
        "failure. The objective, constraints, command/path overrides, and context "
        "documents are authoritative user input. Target, workload, and category hints "
        "may be completed or corrected from project evidence. Inspect the project, "
        "choose conservative evidence-backed details, and submit a complete session "
        "contract without asking questions.\n"
        f"target hint: {target or 'none; determine from the objective and project'}\n"
        f"category hint: "
        f"{optimization_mode.value if optimization_mode is not None else 'none; infer from the measured workflow'}\n"
        f"workload: {workload or 'none'}\nobjective: {objective}\n"
        f"constraints: {list(constraints) or ['none']}\n"
        f"context documents supplied: {len(initial_context)}; their full text is "
        "in USER-SUPPLIED INITIAL SETTINGS and must be incorporated."
    )
    reply = await setup_respond(request)
    for _attempt in range(3):
        if setup.state == SetupState.AWAITING_PREFLIGHT:
            break
        reply = await setup_respond(
            "This is headless mode and no further user input is available. Use the "
            "CLI values and project evidence, submit the complete contract, then "
            "present SESSION_PROPOSAL."
        )
    if setup.state != SetupState.AWAITING_PREFLIGHT:
        raise RuntimeError(
            "Headless init could not construct a complete session contract: "
            + reply.text[:1000]
        )
    print(f"   init: {reply.text}", flush=True)
    preflight = None
    for _attempt in range(3):
        preflight = await setup.run_preflight()
        if preflight.config is not None:
            break
        print(f"   init: {preflight.text}", flush=True)
        if setup.state != SetupState.AWAITING_PREFLIGHT:
            break
    if preflight is None or preflight.config is None:
        raise RuntimeError(
            "Headless init did not produce a contract with accepted preflight evidence: "
            + (preflight.text[:1000] if preflight is not None else "no result")
        )
    config = replace(
        preflight.config,
        observer_model=observer_model or model,
        reasoning_effort=reasoning_effort,
        observer_reasoning_effort=(
            observer_reasoning_effort
            if observer_reasoning_effort is not None
            else reasoning_effort
        ),
        cache_enabled=cache_enabled,
        plan_overrides=resolved_overrides,
        benchmark_runs=benchmark_runs,
        minimum_improvement=minimum_improvement,
        trial_timeout_s=trial_timeout_s,
        constraints=tuple(dict.fromkeys((*preflight.config.constraints, *constraints))),
        flexible_exploration=flexible_exploration,
    )

    engine = EngineSession(config)
    events = engine.events.subscribe()

    async def drain_events() -> None:
        while True:
            event = await events.get()
            try:
                if event.kind == EventKind.LOG:
                    msg = event.payload
                    prefix = {
                        "system": "   ", "agent": ">> ", "observer": "?? ",
                        "user": "<< ", "error": "!! ",
                    }
                    print(f"{prefix.get(msg.role, '   ')}{msg.text}", flush=True)
                elif event.kind == EventKind.CACHE and event.payload.get("hit"):
                    print(f"   cache hit: {event.payload['namespace']}", flush=True)
            finally:
                events.task_done()

    event_task = asyncio.create_task(drain_events())

    try:
        if baseline_only:
            agent = await engine.prepare()
            await agent.run(pause_after_baseline=True)
            print(f"   resume this baseline with --resume {agent.session_id}", flush=True)
        else:
            await engine.run()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"!! Agent error: {e}", file=sys.stderr)
        raise
    finally:
        await events.join()
        event_task.cancel()


async def _run_resumed_headless(project_dir: Path, session_ref: str) -> None:
    """Resume one selected archive without rerunning init or preflight."""
    from eleos.engine.events import EventKind
    from eleos.engine.session import EngineSession

    engine = EngineSession.from_archive(project_dir, session_ref)
    print(
        f"   resume: session {engine._session_artifacts.session_id} from "
        "ready_for_strategy checkpoint",
        flush=True,
    )
    events = engine.events.subscribe()

    async def drain_events() -> None:
        while True:
            event = await events.get()
            try:
                if event.kind == EventKind.LOG:
                    msg = event.payload
                    prefix = {
                        "system": "   ", "agent": ">> ",
                        "observer": "?? ", "user": "<< ", "error": "!! ",
                    }
                    print(f"{prefix.get(msg.role, '   ')}{msg.text}", flush=True)
                elif event.kind == EventKind.CACHE and event.payload.get("hit"):
                    print(f"   cache hit: {event.payload['namespace']}", flush=True)
            finally:
                events.task_done()

    event_task = asyncio.create_task(drain_events())
    try:
        await engine.run()
    finally:
        await events.join()
        event_task.cancel()


if __name__ == "__main__":
    main()
