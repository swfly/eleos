# Autonomous architecture

## Dependency direction

```text
Textual / headless CLI
        -> engine.setup + engine.session + engine.events
        -> projects.SessionContract + projects.ProjectInventory
        -> core.Agent
        -> projects.ProjectRuntime
        -> shell.Runner
```

Init is the only component that decides what a project means. It gives the LLM a generic
file inventory, discovery tools, a full shell, and the exact contract runner. The LLM
submits a structured `SessionContract`; setup validates its schema and safety, renders
the proposal, and starts preflight automatically without a confirmation round.

The initial inventory is context-bounded and ordered shallow paths first. Large
generated-data trees therefore cannot dominate the first model request; the model uses
`list_files`, `search`, and `read_file` to expand only relevant areas.
Setup compacts gathered evidence when needed without imposing exploration or request
budgets. The full unmodified tool history remains in the session transcript.

One session-scoped user-input mailbox spans init and Agent. Plain text is drained just
before the next LLM request in any phase and never cancels work already in progress.
The TUI only transports input; it does not select phase-specific routing policy.

The accepted `ExecutionPlan` passes directly through `EngineConfig` into Agent. Agent
enriches it with generic inventory metadata but never selects commands, tests, profilers,
or measurement strategy.

## Generic experiment interpreter

One sample has a fixed sequence:

```text
reset dedicated paths
-> run untimed prepare commands
-> run and sum timed commands
-> require timed completion and fresh-output evidence
-> require declared artifacts
-> run optional numeric metric command
-> run optional untimed output command
-> run optional observation commands
-> run required validation commands
```

The output command, or the last timed command when no output command exists, supplies the
exact baseline-output oracle. Required validation steps then execute outside the timed
region. Each step can assert allowed exit codes, required substrings, and regular
expressions over stdout/stderr.

Observation commands are also contract-defined. Their raw output is given to the LLM;
the harness contains no tool-specific parser.

## Why there are no project adapters

A project-type label is weak evidence and an unstable extension boundary. Two projects
using the same tool may have completely different build, workload, cleanup, and test
semantics. Conversely, all of those semantics can be described with the same command and
assertion primitives.

Therefore:

- no project type enum exists;
- no project label can drive a branch;
- no test framework has a protocol parser;
- no profiler format has a parser;
- no build tool owns a benchmark class;
- no static fallback detector exists.

Supporting an unfamiliar repository means the LLM submits a different contract, not that
a maintainer writes a new adapter.

## Evidence lifecycle

Before edits, Eleos records `preflight.json` with the accepted contract, generic file
inventory, repository state, environment, and validation assertions. Every measured
candidate is compared mechanically against verified reference samples. Invalid output or
validation makes its timing unusable.

Branches are transactional. Successful branch state is captured as a candidate artifact,
rolled back, and later replayed during consolidation. Persistent hypotheses and lessons
retain both accepted and rejected evidence.

Each session owns:

```text
.eleos/sessions/<session-id>/
  session.json
  checkpoint.json
  preflight.json
  transcript.jsonl
  benchmark-observations.jsonl
  cache-stats.json
  conversation.md
  report.md
```

The transcript records pass boundaries, requests, responses, tools, and harness events.
The remaining files record state and evidence that is not part of the conversational
stream.

`checkpoint.json` is executable state rather than a transcript reconstruction. It is
committed only outside source transactions and resumes at `ready_for_strategy`. The
manifest retains status transitions and resume history under the same stable session
ID. `--list-sessions` enumerates the archive and `--resume <id|latest>` selects one.
