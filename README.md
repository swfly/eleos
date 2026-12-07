<div align="center">

# Eleos

### Contract-driven optimization and repair with no project-specific backends

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Architecture](https://img.shields.io/badge/architecture-contract_driven-111827?style=for-the-badge)](#architecture)

Eleos asks an LLM to understand a repository, define an executable contract, and
iteratively optimize performance or repair a reproducible failure while a mechanical
harness enforces correctness.

</div>

> **Project status:** Eleos is experimental software. Its acceptance gates are designed
> to reject unverified changes, but operating it still grants an LLM substantial access
> to the local development environment. Review the security model before running it.

## Build the Baseline Kit automatically

Complex optimization and repair work often starts without a trustworthy benchmark,
reproducer, or correctness test. Use the bundled
[`initialize-eleos`](skills/initialize-eleos/SKILL.md) Codex skill to inspect the target
project and automatically construct the complete protected Baseline Kit before launching
Eleos. The skill creates missing workload drivers, independent correctness oracles,
deterministic fixtures, freshness evidence, negative controls, integrity checks, an
executable manifest, and the concise initialization prompt that hands those verified
facts to Eleos Init.

```text
Use $initialize-eleos to build and validate a complete Baseline Kit for this project and
goal, then generate the Eleos initialization prompt.
```

The skill establishes what must run and how correctness is decided. It does not perform
a preliminary benchmark or embed timing statistics: Eleos automatic preflight remains
authoritative for the initial measurement and repeat count. See
[Preparing a session with Codex](#preparing-a-session-with-codex) for the full workflow.

## Why Eleos is different

Eleos does not select behavior through adapters keyed to a programming language, build
system, test runner, or profiler. It never selects behavior from a project-type enum.

During init, the LLM inspects the repository and submits one structured contract:

- whether acceptance means optimization or repair;
- which build inputs and artifacts matter;
- which commands prepare the experiment;
- which exact commands are timed;
- how each sample is reset;
- which command produces correctness output;
- which observations can guide optimization;
- which validation commands and output assertions must pass.

Transactional edit authority is owned by the harness rather than inferred by the LLM.
For normal sessions it covers the whole project root; paths outside that root remain
unavailable to transactional source edits.

One session performs one kind of accepted work. An optimization contract cannot turn
into repair merely because its benchmark is not yet usable, and a repair contract does
not also optimize performance. A prerequisite repair and the subsequent optimization
are separate sessions.

The harness validates paths and commands, presents the proposal, automatically runs its
preflight, and then interprets the accepted contract without knowing what language or
build system is involved.
The initial repository map is context-bounded; the LLM expands only relevant paths with
generic discovery tools, so generated data in a large repository cannot flood init.

## Core loop

```text
inspect -> define contract -> preflight -> observe -> hypothesize
        -> diagnose or edit -> measure candidates -> verify -> consolidate
        -> continue from evidence
```

No change is accepted from an LLM claim. Optimization requires measured improvement,
stable output, and declared validation. Repair requires a preflight-reproduced failure,
then a candidate that exits successfully while preserving stable output and passing all
declared validation. Repair completion assertions qualify the nonzero baseline's failure
stage only; a successful candidate may remove those failure symptoms and is judged by
its zero exit, current-sample output/artifacts, exact baseline output, and validation.
LLM request and hypothesis counts are audit sequences. Optimization completes after
the planned directions have evidence-backed conclusions. User cancellation, an unavailable
external prerequisite, or a mechanically verified repair can also end a session.
When causal evidence is insufficient, strategy may select a diagnostic direction
instead of forcing a candidate edit. Read-only diagnostics or transactionally rolled
back instrumentation produce durable decision evidence but are never eligible for
candidate acceptance. When diagnosis identifies a source change for an A/B, the
Agent can implement and verify it in the same transaction. Calling `run_target`
submits the edits to the ordinary candidate acceptance process.
Repeated equivalent mechanical failures without a new
discriminator close that implementation path rather than creating another retry script.
A branch blocked by a missing tool or authority ends only that direction and returns its
evidence to strategy. The session ends as blocked only when strategy determines that no
material alternative remains.

When a contract declares preparation and editable build inputs, preflight temporarily
makes those inputs stale and runs reset plus preparation through the exact contract
Runner before accepting the baseline. Their timestamps are restored afterward. This
rejects build commands that exit successfully only because artifacts were already
current. Fresh reference/candidate failures retain their exact benchmark variant,
phase, exit status, timeout, and diagnostic tail for the next strategy request.

After preflight the Worker reads representative source ranges and records a shared
architecture overview with file and symbol references, module responsibilities, and data
flow in `code-map.json`. Each direction describes a suspected mechanism and an observable
prediction. Method sessions test variants against a named control and decision criterion.
The Worker investigates the first open direction in plan order. Closing a direction
requires evidence from at least one of its own completed experiments. A completed measurement
can inform several directions through links that explain its implication for each.
Each experiment uses the existing transactional verification and consolidation gates.
Strategy and branches inherit the architecture map. A changed file marks its entries
for review. Large maps can be consulted by path without loading their entire contents.

The Web exploration tree shows current and archived directions, method sessions, controls,
experiment outcomes and closure evidence. Methods have no fixed experiment count.
The optimizer continues past its performance target until each planned direction has
a conclusion or a documented external blocker. Unresolved directions retain their
inconclusive status and outstanding variants. A verified repair ends the repair run.
Within an experiment, recurring tool observations trigger a warning and then a return
to planning if the repetition persists. Two successive stalled experiments on the same
baseline retire that method. If two successive methods stall this way, the direction
is recorded as inconclusive and the next direction starts.
Checkpoints preserve the selected direction, open methods and experiment history.
Experiments predating the tree remain available for inspection and citation.

At phase boundaries, Eleos keeps the LLM's working context small without discarding the
evidence needed for the next action. The selected branch receives a bounded, deduplicated
set of exact discovery results from strategy. Strategy can select earlier results by
their displayed evidence IDs when they matter to the chosen branch. The Markdown
conversation shows prompt changes, tool previews and token usage, with line numbers
into the complete JSONL transcript. Selected evidence survives rejected branches
and session resume while the source tree is unchanged; a committed candidate invalidates
old source observations. The harness derives a short summary from each completed
direction and its recorded outcome. Every later strategy request receives the complete
summary index, including the earliest attempts. Detailed recent outcomes remain bounded
in the live prompt, while the complete tool stream and hypothesis history stay archived
and searchable.

Within a branch the Worker can attach a brief finding and next check to its next
tool calls. The next provider request starts at that handoff and keeps the contract,
selected direction, user constraints and results of the new calls. Long branches
also roll over roughly 60,000 characters of recent interaction history. Earlier
observations remain available through `recall_tool_result`. The live handoff shows
current verification state and pointers to earlier evidence. A direction citing
an earlier hypothesis as `#N` also receives its recorded outcome and archived
edit locations. Cumulative provider usage is reported separately.

For opaque failures, the Agent receives a compact inventory of diagnostic executables
discovered on the current platform. `run_diagnostic` can inspect that inventory, run a
tool with an explicit argv, or keep an observer running around one exact target sample.
Diagnostic output and dumps/traces written to the reported session diagnostic directory
are archived as evidence but never affect candidate acceptance; only `run_target` can
verify a change.

In a branch, `run_diagnostic(action="experiment")` takes a short `probe` and an
optional ordered `steps` array. Each entry declares a `command` and may declare
`assertions` over its stdout or stderr and `fresh_output_paths`. The probe requires
at least one such check. Eleos checks the current run before starting dependent steps
and records failures, skipped steps, and log paths in the hypothesis history.
`inspect_hypothesis` returns archive paths and reports missing logs. Use
`inspect_hypothesis(hypothesis_id="#94", view="edits")` to list a prior direction's
archived edits, then pass an `edit_index` to retrieve its recorded source text. The session
report records Worker requests, provider token usage, command time, skipped work, and
candidate measurement outcomes by hypothesis.

During branch and consolidation work the Agent also has `run_shell`, a full host shell
with arbitrary accessible working directories, structured environment overrides, stdin,
output decoding, and explicit timeouts. It is intended for real build commands, local
experiments, process inspection, and debugger orchestration that cannot be expressed by
the immutable target contract. Complete output is archived under the session; the TUI
shows the exit status, output tail, and log path. Shell results never satisfy candidate
acceptance, and source changes continue through transactional edit/create tools.

## Security and data handling

Eleos is not a sandbox. Init and Agent shell tools run with the permissions of the
current operating-system user and may execute commands in any accessible working
directory. Transactional source-edit tools and declarative runtime plans have narrower
project boundaries, but those boundaries do not reduce the technical authority of the
host shell.

Run Eleos only in an environment where that authority is acceptable. Prefer a disposable
worktree, container, virtual machine, or dedicated low-privilege account. Do not expose
production credentials, deployment control planes, SSH agents, or unrelated writable
data to an Eleos process.

The configured LLM provider may receive repository metadata, selected source content,
prompts, commands, and command output. A session also persists detailed local evidence
under `.eleos/sessions`, including transcripts and tool results. Treat both provider
traffic and session archives as potentially sensitive; inspect archives before sharing
them. Provider usage may incur cost.

## Install

From a source checkout:

```bash
cd eleos
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows PowerShell, activate the environment with
`.\.venv\Scripts\Activate.ps1` instead.

## Provider and API key

Eleos does not provide an LLM account, API key, proxy, or bundled offline model. A
provider and API key are required. Before starting either the TUI or headless mode,
choose a provider, obtain an API key from that provider, and expose it to the Eleos
process through environment variables. The `--model` value must use the matching
LiteLLM provider prefix.

| Provider | Required environment | `--model` form |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `openai/<model>` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic/<model>` |
| OpenAI-compatible endpoint | `OPENAI_API_KEY` and `OPENAI_API_BASE` | `openai/<model-id>` |

For example, choose one provider configuration in the same terminal that will launch
Eleos. Replace every placeholder, including the model name:

```bash
# OpenAI
export OPENAI_API_KEY="<your-openai-api-key>"

# Anthropic
export ANTHROPIC_API_KEY="<your-anthropic-api-key>"

# An OpenAI-compatible service
export OPENAI_API_KEY="<your-provider-api-key>"
export OPENAI_API_BASE="https://provider.example/v1"
```

PowerShell uses `$env:OPENAI_API_KEY = "<key>"`,
`$env:ANTHROPIC_API_KEY = "<key>"`, and
`$env:OPENAI_API_BASE = "https://provider.example/v1"`. Other providers use the
environment variables and model prefixes documented by LiteLLM.

Never paste an API key into the TUI input, an Eleos prompt, a project file, or a command
argument. Prefer your shell's secret facility or a dedicated low-privilege environment;
environment variables are inherited by commands launched from that terminal.

The chosen model must reliably support tool calling and enough context for repository
work. The Observer uses the same model and credentials unless `--observer-model` selects
another provider/model combination. Use `--reasoning-effort` to pass a provider-supported
reasoning level to every Worker request, including init. The Observer inherits that level
unless `--observer-reasoning-effort` overrides it. Unsupported values fail at the provider;
Eleos does not infer capabilities from the model name.

## Quick start

After installing Eleos and configuring the provider and API key, start the local Web
console with the zero-configuration command:

```bash
python -m eleos
```

Open <http://127.0.0.1:8765>. The console guides you through three steps:

1. Select the source project directory, then import a Baseline Kit or describe the task.
2. Open **连接与设置**, enter the API base and key, click **刷新可用模型**, and select
   a model. Compatible services are queried at `<API base>/models`; you can also type
   a model name if the service does not expose a list.
3. Click **开始任务** when the readiness message says the required fields are filled.
   Init inspects the evidence and authors a contract; automatic preflight must pass
   before the Agent proceeds. Missing information is requested in the central run pane.

The left column handles task setup, the center shows the live Worker log, and the
right column is the independent read-only Observer conversation. Advanced command,
constraint, sampling, and timeout settings are collapsed and normally need no input.
To select an initial project directory or a different port from the command line:

```bash
python -m eleos /path/to/project --port 8765
```

The legacy Textual interface remains available with `python -m eleos --tui`.

The repository also includes convenience launchers:

```bat
run_eleos.bat
```

```bash
bash run_eleos.sh
```

Both invoke `python -m eleos` and forward any additional arguments.

Describe the target, representative workload, objective, constraints, and correctness
requirements. Eleos inspects the project, presents `SESSION_PROPOSAL`, and automatically
runs the contract preflight.

### Run the browser console

The explicit equivalent of the default launch is:

```bash
python -m eleos /path/to/project --web --port 8765 --model openai/<model>
```

Open <http://127.0.0.1:8765>. The page shows the live event stream, Agent state,
accepted changes, archived Sessions, setup context, Observer queries, and stop/finish
controls. The server binds to localhost by default. Every setting, including the API
key, is saved in this browser's local storage and restored on the next visit; the key
is never written to the session archive. A Web session archive is created as soon as
you click **Start**; the center pane shows its local directory and opens
`transcript.jsonl`, including Init failures that happen before an Agent is created.
The Web console uses the same
LLM-authored contract, preflight, transaction, and acceptance path as the TUI.

### Import a Baseline Kit

In **优化包**, enter the local kit directory, its `manifest.json`, or a UTF-8 Markdown /
TXT initialization handoff, then click **读取**. Directories use `manifest.json`;
archives should be extracted first. Import reads documents in place and does not copy
protected scripts or fixtures into the source project. A manifest's optional
`project_root` fills the project field, and `handoff_file` includes a companion handoff
inside the kit directory. The documents together must fit within 512 KiB; large
fixtures and evidence remain referenced by their original paths.

After importing, the task objective can be left blank: Init uses the kit's goal and
objective, including repair goals, without substituting a default speedup request.
Old free-form manifests remain supported. A displayed `ready` status is the kit
author's claim; only Init verification and automatic preflight establish the executable
contract and accepted baseline. The bundled `initialize-eleos` skill now produces
`manifest.json` plus `eleos-handoff.md` with the project, goal, readiness, prerequisites,
commands, trust evidence, and remaining limitations needed for this workflow.

## End-to-end optimization example

The repository includes a deliberately naive prime-summing program and semantic tests
under `examples/slow_primes`. This example exercises LLM-authored init, automatic
preflight, transactional editing, candidate measurement, correctness validation,
acceptance, and session reporting.

First verify the unoptimized project from the repository root:

```bash
cd examples/slow_primes
python -B slow_primes.py 20000
# 21171191

python -B -m unittest -q
# Ran 2 tests ... OK
cd ../..
```

The initial implementation uses trial division up to each candidate value. On the
development machine it takes about 1.7 seconds for this workload; absolute time will
vary by machine.

### Run it in the TUI

With the provider environment variables set, launch the example without `--headless`:

```bash
python -m eleos \
  --tui \
  --mode runtime \
  --run-command "python -B slow_primes.py 20000" \
  --test-command "python -B -m unittest -q" \
  --build-input slow_primes.py \
  --constraint "preserve sum_of_primes(limit) semantics for arbitrary non-negative limits" \
  --constraint "do not add third-party dependencies" \
  --benchmark-runs 3 \
  --min-improvement-percent 5 \
  --model openai/<model> \
  examples/slow_primes
```

PowerShell users can put the command on one line or replace each trailing `\` with a
backtick. If a session picker appears, choose **New Session**. When the Agent pane asks
what to optimize or repair, enter this complete request:

```text
Optimize slow_primes.py. Measure the exact workload that sums all primes below 20000
and make it at least 3x faster. Preserve the printed result and the general
sum_of_primes(limit) behavior for arbitrary non-negative limits. Keep the existing unit
tests passing and do not add third-party dependencies.
```

Init then shows repository and provider progress, submits and renders the exact
`SESSION_PROPOSAL`, and runs preflight automatically. No confirmation click is required.
Once Agent work starts, ordinary text in the Agent input is queued as context for the
next model request; `/reject reason` rejects and rolls back the active direction. The
Observer input or `/ask question` can explain recorded evidence but cannot change the
source or acceptance decision. Press `F2` to inspect the current model context.

### Run it headless

For the same test without Textual, keep the provider variables set and pass the complete
objective on the command line:

```bash
python -m eleos --headless \
  --mode runtime \
  --target slow_primes.py \
  --workload "sum all primes below 20000" \
  --objective "Make the exact workload at least 3x faster" \
  --run-command "python -B slow_primes.py 20000" \
  --test-command "python -B -m unittest -q" \
  --build-input slow_primes.py \
  --constraint "preserve sum_of_primes(limit) semantics for arbitrary non-negative limits" \
  --constraint "do not add third-party dependencies" \
  --benchmark-runs 3 \
  --min-improvement-percent 5 \
  --model openai/<model> \
  examples/slow_primes
```

The run should proceed through these mechanically visible stages:

1. Init inspects the example, runner-verifies the proposed commands, and prints a
   `SESSION_PROPOSAL` that times `python -B slow_primes.py 20000`, preserves stdout
   `21171191`, and runs the unit tests as validation.
2. Automatic preflight executes that exact contract and records the baseline. It is
   reused as the initial Agent evidence rather than immediately benchmarked again.
3. Agent investigates and edits `slow_primes.py` transactionally. Each candidate must
   keep exact stdout, pass both unit tests, improve the measured current best, and
   contribute toward the 3x session objective.
4. On success, Eleos prints `Done. Best: ... (...x speedup)` and writes the final report
   into the example's `.eleos` session archive. If the model cannot produce a verified
   improvement, Eleos retains the original or last verified source and reports the
   blocker instead of accepting an unverified edit.

Inspect the accepted result and its evidence:

```bash
git diff -- examples/slow_primes/slow_primes.py
python -B examples/slow_primes/slow_primes.py 20000
python -B -m unittest discover -s examples/slow_primes -q
python -m eleos examples/slow_primes --list-sessions

# Substitute the session ID reported above.
python scripts/render_session.py \
  examples/slow_primes/.eleos/sessions/<session-id> \
  --output session.html
```

To repeat the demonstration from the deliberately slow baseline:

```bash
git restore -- examples/slow_primes/slow_primes.py
```

LLM decisions and measured speedups are intentionally not deterministic. The fixed
parts of this test are the workload, correctness output, validation suite, acceptance
rules, transaction behavior, and archived evidence.

A repair request is ordinary natural language; no exit code is required:

```text
Reproduce the shutdown failure, find and fix its underlying cause, make the workload
exit successfully, and preserve the completed semantic output.
```

The TUI input remains active throughout the session. Plain text entered during init,
preflight, strategy, branch work, verification, or consolidation is queued for the next
LLM request and retained across phase transitions. It does not cancel the provider
request, tool, command, or measurement already in progress. `/reject` is the explicit
exception: it immediately rejects the current direction, cancels its pending model/tool
execution, rolls back its transactional edits, and moves on; `/reject reason` records
the reason with the rejected hypothesis.

A separate read-only Observer answers questions about recorded session events on demand.
Enter a question in the Observer input or use `/ask <question>` from the TUI Agent input.
Every non-empty Observer query calls the Observer LLM. Each request receives the complete
direction-summary index, a few recent Observer turns, bounded recent session evidence,
and focused older evidence when lexical retrieval finds it. Retrieval only controls the
context supplied to the model; there is no local relevance gate, including when no session
events have been recorded yet. Observer has no project tools and never enters the Agent
input mailbox or controls Worker decisions. Select a different model with
`--observer-model` or use the default `--model`.

After preflight, Eleos locks a timeout cap for candidate trials. The automatic cap is
`max(300 seconds, 3 x baseline timed wall time)` and never raises a lower timeout already
declared by the contract. It applies to timed, metric, output, observation, and validation
commands, but not to untimed preparation such as a required build. Override it with
`--trial-timeout-s SECONDS` when the workload has a known bound.

For automation, headless mode runs the same LLM-authored init before optimization:

```bash
python -m eleos --headless \
  --objective "Make the requested incremental build workflow 20% faster" \
  --constraint "preserve public behavior" \
  --model anthropic/<model> \
  /path/to/project
```

`--target`, `--workload`, and `--mode` are optional init hints, not adapter selectors or
execution policy. If omitted, the init LLM infers their display/context values from the
objective, repository evidence, and executable contract. If a hint conflicts with
verified project evidence, the contract value wins. Commands, measurement scope, and
acceptance always come from the contract.

## The session contract

The model calls `submit_session_contract` with a generic goal and typed plans.

| Contract | Responsibility |
|---|---|
| `SessionContract.goal` | `optimize` or `repair`; selects generic acceptance semantics |
| `ExecutionPlan` | Target label, build inputs, artifacts, and display metadata |
| `MeasurementPlan` | Reset, prepare, timed, completion, fresh-output, probe, and observation data |
| `ValidationPlan` | Commands plus generic exit-code, substring, and regex assertions |

Commands are argv arrays, never implicit shell strings. Cleanup is not a command: reset
paths may name files, symbolic links, or directories, but must stay under dedicated
`.eleos/build/...` or `.eleos/measurements/...` storage. This lets the LLM choose project
semantics without receiving unbounded deletion authority.

Init can use `run_contract_command` to execute an exact proposed `CommandSpec` through
the same runner as preflight, including argv, cwd, environment overrides, timeout,
process-group handling, optional verbatim stdin, and captured output. Explicit
interpreters can receive scripts through stdin when their command-string argv parsing
is not stable. `run_shell` is broader host-shell
exploration and is deliberately not considered proof of equivalent argv behavior.

Repair contracts declare `completion_assertions`, `fresh_output_paths`, or both. Timed
stdout/stderr assertions prove the workload reached the relevant stage. Fresh paths are
snapshotted after preparation and must contain a file created or changed by that timed
sample, so stale external output cannot validate a failure. External freshness paths are
observed read-only and are never reset or deleted by the harness.
If the workload's semantic evidence exists only in captured process output,
`output_command_input` routes the current timed stdout, stderr, or their combination to
the output probe's stdin for deterministic summarization.

The effective sample count remains harness-controlled. A contract may suggest a count,
but the baseline pilot and explicit CLI policy determine and lock it.

## Architecture

```mermaid
flowchart TB
    User[User objective and constraints] --> Init[LLM init]
    Inventory[Generic file inventory] --> Init
    Read[Read-only exploration tools] --> Init
    Shell[Full init shell] --> Init
    Exact[Exact contract command runner] --> Init
    Init --> Contract[Validated SessionContract]
    Contract --> Runtime[Generic contract interpreter]
    Runtime --> Runner[Async argv runner]
    Runtime --> Gate[Output and assertion gate]
    Contract --> Agent[Optimization / repair agent]
    Agent --> Tools[Read / search / edit / measure]
    Tools --> Runtime
    Agent --> Evidence[Sessions / candidates / hypotheses / benchmarks]
    Evidence --> Observer[Read-only Observer]
    Observer --> User
```

The boundary is deliberate:

- LLM: project understanding, experimental design, hypotheses, and code changes.
- Harness: schemas, path safety, process execution, timing, rollback, and acceptance.

An unfamiliar project normally requires only a different LLM-authored contract. If the
current primitives cannot express a needed capability, Eleos extends the generic
contract and interpreter rather than adding a project adapter.

## Evidence and provenance

Every run writes an authoritative session archive:

```text
.eleos/sessions/<session-id>/
  session.json
  checkpoint.json
  preflight.json
  transcript.jsonl
  benchmark-observations.jsonl
  diagnostics/
  cache-stats.json
  conversation.md
  report.md
```

Render the full session as HTML:

```bash
python scripts/render_session.py \
  /path/to/project/.eleos/sessions/<session-id> \
  --output session.html
```

The renderer combines LLM requests, tool calls, harness events, contract data, benchmark
samples, cache statistics, and the final report.

After preflight, Eleos atomically checkpoints the accepted contract, locked benchmark
policy, exact correctness baseline, compacted Agent trunk, and mechanical progress only
at transaction-free strategy boundaries. When a connection drops or the provider is
temporarily unavailable, Init and the Agent automatically retry the current model request
until it succeeds or you stop the work. The delay starts at one second and doubles up to
30 seconds. Completed tools and measurements keep their results. Observer queries
default to three attempts.
A stopped process can resume any
resumable archive by ID; `latest` is only a convenience alias over the same archive
index:

```bash
python -m eleos /path/to/project --list-sessions
python -m eleos /path/to/project --resume <session-id>
python -m eleos /path/to/project --headless --resume latest
```

An interrupted branch has a durable rollback journal. Resume restores it only when the
file still matches Eleos's recorded write; a later external edit causes an explicit
conflict instead of being overwritten.

Init also supplies a concise display-only session title as contract metadata. It never
affects runtime behavior. When the TUI starts without an explicit `--resume` and finds
resumable archives, it opens a session picker showing title, status, last activity, and
session ID. Choose an archive to continue, or choose **New Session** to enter init.

LLM responses are consumed as streams and committed to the cache and transcript only
after a complete response. Provider controls are `ELEOS_LLM_TIMEOUT_S` (initial-response
and between-chunk inactivity timeout, default 180 seconds),
`ELEOS_LLM_TOTAL_TIMEOUT_S` (hard limit for one complete stream, default 1800 seconds),
`ELEOS_LLM_RECONNECT_ATTEMPTS` (optional positive attempt limit for all roles), and
`ELEOS_LLM_RECONNECT_INITIAL_S` / `ELEOS_LLM_RECONNECT_MAX_S` (backoff bounds).
With an explicit attempt limit, the live workflow pauses when the limit is reached.
Use `/continue` to retry the same request or send new context for the retry.

## Useful options

```text
--headless                    run without Textual
--flexible                    use the streamlined single-loop engineering mode with
                              mechanical checkpoints, revert_edits, and trailing ledger
--model MODEL                 Worker model routed through LiteLLM
--observer-model MODEL        read-only Observer model (defaults to Worker model)
--reasoning-effort EFFORT     Worker reasoning effort passed to the provider
--observer-reasoning-effort EFFORT
                              Observer effort (defaults to Worker effort)
--list-sessions               list archived sessions and resumability
--resume ID                   resume an archived session ID or latest
--trial-timeout-s SECONDS     candidate command timeout cap (0 selects baseline policy)
--target TEXT                 target/workflow hint for init
--workload TEXT               representative workload hint
--objective TEXT              performance target or repair outcome
--mode runtime|build          optional display-category hint for init
--constraint TEXT             binding constraint; repeatable
--context-file PATH           UTF-8 workflow/background document; repeatable
--benchmark-runs N            explicit sample count; 0 uses harness policy
--min-improvement-percent N   acceptance threshold
--no-cache                    disable exact LLM/cache reuse
--inspect                     print generic repository inventory only
```

Explicit `--run-command`, `--build-command`, `--test-command`, `--artifact`, and
`--build-input` values are passed to init as binding user constraints. They do not select
a built-in backend.

## Limitations

- Natural-language constraints guide the model but are not all mechanically provable.
- Validation quality is only as strong as the accepted session contract and baseline
  output oracle.
- Observation commands return raw diagnostics. Eleos does not parse tool-specific
  profiler formats.
- Performance results remain workload- and machine-specific.
- A repair baseline must fail reproducibly; candidates cannot normalize the exit code,
  suppress the failure, alter the reproducer, or weaken contract assertions.

## Complex workflows

For a long or operationally complex benchmark, put the background in a UTF-8 Markdown
file and pass it with `--context-file`. Include the exact preparation/deployment
commands, environment variables, timed boundary, representative inputs, validation
commands, success assertions, files expected to be relevant, and important side effects.
Init explores the repository, distills that document into a proposed contract, and shows
the exact plan before execution. The full document remains in the session transcript
while later Agent phases receive compact contract rationale and evidence.

If the objective concerns one stage inside a larger application, the contract may use a
numeric metric probe over artifacts emitted by that exact workload. Eleos will not
silently treat whole-application time as the stage metric.

## Preparing a session with Codex

The repository includes an optional
[`initialize-eleos`](skills/initialize-eleos/SKILL.md) skill for turning a feature,
performance target, or reproduced failure into a protected executable Baseline Kit and
a pasteable Eleos initialization prompt. When a trustworthy test does not exist, the
skill constructs a workload/reproducer, independent oracle, fixtures, negative control,
and integrity manifest before declaring the handoff ready. It does not pre-benchmark or
inject preliminary statistics into the prompt; Eleos preflight owns pilot measurement
and repeat selection. After installing the skill in Codex, invoke it with a project root
and one concrete goal, for example:

```text
Use $initialize-eleos to investigate this project and prepare an optimization baseline
and Eleos initialization prompt for the requested workload.
```

The skill does not implement the production optimization or repair. It never submits a
contract or declares a baseline accepted; Eleos Init and automatic preflight remain
authoritative.

## Development

```bash
python -m pip install -e ".[dev]"
python -m compileall -q eleos
python -m pytest -q
```

Read [AGENTS.md](AGENTS.md) before changing init, measurement, or acceptance behavior.
The durable invariants are in
[docs/harness-design-contracts.md](docs/harness-design-contracts.md), and the init-time
session contract is described in [docs/session-detector.md](docs/session-detector.md).

## License

Eleos is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
