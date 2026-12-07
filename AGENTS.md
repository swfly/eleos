# Eleos maintainer guide

Eleos is an LLM-driven program optimization and repair harness. Its defining architectural constraint is
that project semantics come from an init-time LLM contract, never handwritten project
types or strategy branches.

## Non-negotiable architecture

```text
generic inventory + discovery tools + full init shell
            -> LLM init
            -> validated SessionContract
            -> automatic preflight
            -> generic command/measurement/assertion interpreter
            -> improvement Agent
```

Do not add language, framework, build-system, test-runner, or profiler adapters. Do not
add enums or conditionals that map a project label to commands or policy. `project_type`
is display-only metadata and must never drive behavior.

If an unfamiliar project needs a capability, extend the declarative contract or generic
interpreter so the LLM can describe that capability. The extension must make sense
without naming a concrete ecosystem.

## Contracts

- `SessionContract`: executable build, test/measurement, and validation data plus a
  harness-owned modification boundary. Its generic `goal` selects measurable
  optimization or repair of a reproduced failure. Objective, constraints, comments,
  rationale, and evidence are Agent prompt context and provenance rather than
  project-behavior selectors.
- `ExecutionPlan`: build inputs, artifacts, and display metadata. Edited source files
  are discovered and tracked dynamically by the transaction layer.
- `MeasurementPlan`: reset paths, untimed preparation, timed commands, generic timed
  completion assertions, fresh-output paths, optional numeric metric probe, output
  probe with optional current timed-output stdin routing, optional observation commands,
  and evidence.
- `ValidationPlan`: ordered commands with generic result assertions.

Commands are argv arrays and run without an implicit shell. Destructive cleanup commands
are rejected. Reset paths may name files, symbolic links, or directories, but are
restricted to dedicated `.eleos/build/...` or `.eleos/measurements/...` storage.
`run_shell` is intentionally a full host shell and is the exception to the argv-only
runtime contract. Init uses it to investigate contract commands; active Agent branch
and consolidation transactions use it for real build, execution, inspection, and
debugging workflows. It runs with the harness user's permissions, may use any accessible
working directory, and archives full output while returning a bounded preview. Shell
results are development evidence, never mechanical candidate acceptance. Source edits
must still use transactional edit/create tools so rejection and rollback remain exact.
The shell's technical access does not authorize bypassing the transaction layer or
editing source outside the project root. External mutation is limited to explicit
workflow side effects required by the user's workload; preserve unrelated external
state.
`run_contract_command` executes an exact proposed `CommandSpec` through the same config
translation and Runner used by preflight and Agent measurements. Shell-probe success is
not evidence that a differently parsed argv command works.
`CommandSpec.stdin` is optional verbatim text piped to the declared executable and then
closed. It is the generic mechanism for explicit stateful interpreters whose script
cannot be represented reliably as one argv element; it does not enable an implicit shell.

## Core invariants

### Contract construction and authority

- Conversational and headless runs both require an LLM-authored contract.
- A textual `READY` cannot bypass contract submission and automatic preflight.
- One session has one mechanical acceptance goal. Init must preserve the user's
  requested `optimize` or `repair` goal and may not silently convert between them.
  Prerequisite repair and follow-up optimization require separate sessions.
- A rendered session proposal proceeds directly to preflight. Optimize preflight must
  succeed. Repair preflight must reproduce a bounded nonzero failure and capture stable
  correctness output after all preparation succeeds and declared completion/freshness
  evidence proves the target stage was reached. Preparation, completion, metric, output,
  and artifact failures never satisfy a repair baseline. Any mismatch returns to init
  for a corrected contract and proposal.
- In repair contracts, completion assertions qualify the nonzero baseline's failure
  stage and are not applied to an exit-zero candidate, which may legitimately remove
  the asserted failure symptom. Candidate acceptance still requires exact baseline
  correctness output, current-sample freshness/artifacts, and declared validation.
- Fresh-output paths may name accessible external files or directories. The interpreter
  snapshots them after preparation and requires a file to be created or changed by the
  timed command. This is observation-only authority and never permits external deletion.
- Read-only discovery may inspect accessible paths outside the project root. Declarative
  runtime mutation, reset, transaction, and rollback paths remain project-scoped; the
  full init shell is the explicit exception.
- Normal Agent transactional edit authority covers the whole project root. The harness
  supplies this boundary; Init must not infer, narrow, or submit edit permissions from
  the target, project labels, repository evidence, or any other project semantics.
  External paths remain unavailable to transactional source edits.
- Init may execute arbitrary shell probes without confirmation so it can validate
  commands and workloads before contract submission. Accepted runtime plans remain
  declarative argv contracts.
- Contract submission performs schema and safety validation only. Preflight executes
  preparation, the workload, output probes, and goal-appropriate validation; executable
  failures return to the same Init tool loop with captured diagnostics.
- When preparation and ordinary declared build inputs exist inside the modification
  boundary, preflight temporarily makes those inputs stale and executes reset plus
  preparation through the contract Runner before the baseline. It restores their
  timestamps afterward. A no-op success against already-current artifacts does not
  prove that Agent edits can be rebuilt.
- External absolute command executables must exist when the contract is submitted.
- Automatic preflight recovery pauses when the same failure recurs without new
  evidence. A different failure is evidence to diagnose, not a consumed attempt.
- Agent never re-detects or replaces an accepted contract.
- Project labels and `OptimizationMode` never select runtime behavior.
- Target, workload, and `OptimizationMode` are inferred contract context/display
  metadata. Optional CLI values are hints; headless mode must not invent a default mode,
  reject an otherwise valid contract over a hint mismatch, or overwrite the accepted
  contract value.
- Init must preserve the user's requested performance scope. It may not silently narrow
  the measured work to make a run cheaper; reset and preserved state must be explicit in
  the proposal and consistent with that scope.
- User-supplied reset paths are binding contract inputs. Init must include them exactly,
  and the generic interpreter enforces them without inferring project semantics.

### Measurement and acceptance

- Repeat count is selected and locked by the harness after the baseline pilot unless the
  user explicitly supplies `--benchmark-runs`.
- Candidate trial timeout is selected and locked after preflight. The automatic cap is
  the greater of 300 seconds or three times baseline timed wall time, bounded by lower
  contract command timeouts; `--trial-timeout-s` supplies an explicit cap. Untimed
  preparation retains its declared timeout.
- Failed validation invalidates timing. In a repair session the reproduced baseline is
  diagnostic rather than valid timing; every edited candidate must exit successfully,
  preserve exact baseline output, and pass required validation.
- Fresh reference and candidate benchmark failures retain their variant, phase, exit,
  timeout, and bounded diagnostic tail across transaction suspension and verification
  invalidation. Later strategy must receive the actual mechanical failure rather than a
  generic unverified-edit message.
- Exact baseline output remains mandatory in addition to declared validation steps.
- A declared metric probe may extract one finite positive numeric sample from an
  artifact produced by the exact timed workload. External wall time remains diagnostic;
  the correctness output remains separate and deterministic.

### Transactions and evidence

- Every edit is transactional; failed branches and integrations roll back.
- Source tracking is write-driven. Init does not predict a tracked-files list; the
  transaction layer records each file on its first actual edit or creation.
- A branch with no net filesystem change does not trigger expensive measurement.
- Performance tradeoffs require explicit user authorization.
- Hypotheses and outcomes are persisted even when rejected.
- Diagnosis is a first-class non-candidate branch outcome. Read-only investigation or
  transactionally rolled-back instrumentation may produce durable decision evidence
  without invoking candidate measurement. It can never be accepted as an optimization.
- An optimization session may promote an active diagnosis to a candidate in the same
  transaction. A source A/B uses the normal edit, verification, and consolidation path.
  Phase-local tool visibility and an unimplemented candidate are internal next steps.
- Checked diagnostic experiments declare an executable probe and dependent steps.
  The current probe must satisfy at least one runtime output or freshness check before
  dependent commands can start. Failed steps and skipped work are mechanical evidence
  regardless of the model's branch label. A diagnostic decision and its evidence feed
  the next strategy request without changing the session acceptance contract.
- Mechanical failures preserve the model's bounded diagnosis plus exact phase, exit,
  timeout, and stderr evidence in the hypothesis ledger. Retrying an equivalent
  implementation requires new evidence that predicts a materially different result.
- Consolidation lessons feed the next strategy request.
- Phase-local LLM/tool history is compacted after strategy and consolidation; the full
  unmodified event stream remains in the transcript for auditability.
- Strategy compaction carries a bounded, deduplicated working set of exact discovery
  evidence into the selected branch and across safe-boundary checkpoints. Branches
  using only discovery tools can carry those results back into strategy. Rejected
  edited branches return to their pre-branch evidence. A committed source baseline
  invalidates old observations.
- The harness records a bounded summary of the outcome for every completed direction.
  Every repeated strategy prompt contains the complete per-session summary index plus
  bounded recent hypothesis details and integration lessons. Complete detailed
  experiment history remains durable and is retrieved through generic hypothesis
  search/inspection tools rather than copied into every provider request.
- A malformed or tool-shaped strategy response receives explicit structural feedback
  with its tools still available; it must not be interpreted as an empty strategy.

### LLM lifecycle and persistence

- Init receives a bounded shallow repository map and expands relevant paths through
  generic discovery tools; generated artifacts must not flood the first LLM request.
- Init remains in one evidence-driven discovery and contract-construction loop. All
  discovery and verification tools remain available until a valid contract is
  submitted. Provider request sequences are audit metadata: they never force
  submission, disable tools, reject work, or terminate the session.
- Init uses bounded evidence compaction to control prompt size while the full tool
  history remains in the session transcript for auditability.
- After preflight the Worker maps the workload architecture against real source
  locations and proposes mechanisms with distinct observable predictions. Each direction
  owns persistent method sessions and each method owns controlled variant experiments.
  The harness selects the first open direction in plan order. Closure requires a completed
  local experiment and may also cite evidence explicitly linked from other directions.
  Repeated tool observations can return a stalled branch to planning with an inconclusive
  outcome. Retire repeatedly stalled methods and record unresolved directions honestly.
  The source experiment retains its control and outcome.
  Safe-boundary checkpoints own this tree and its selected direction.
  Later work inherits the code map and checks changed file anchors before relying on them.
- Strategy, branch, consolidation, and the outer Agent workflow have no request,
  hypothesis, retry, or phase-count budgets. Optimization continues through the planned
  directions, including after meeting the performance target. A verified repair, user
  stop, or concrete unavailable external condition can terminate work. User-specified
  time or cost limits may add an explicit independent budget.
- A branch-level `blocked` result ends only that direction and becomes evidence for the
  next strategy request. Only strategy may declare the session globally blocked after
  considering the retained evidence and remaining alternatives.
- Each provider attempt consumes a streaming response with a finite initial-response and
  between-chunk inactivity timeout (`ELEOS_LLM_TIMEOUT_S`, default 180s) plus a hard
  total timeout (`ELEOS_LLM_TOTAL_TIMEOUT_S`, default 1800s).
  Transient transport, timeout, throttling, and 5xx failures reconnect with capped
  exponential backoff. Init and Worker retry the current request until success or
  cancellation by default. Observer queries default to three attempts. An explicit positive
  `ELEOS_LLM_RECONNECT_ATTEMPTS` caps attempts for all roles and preserves the live
  workflow's manual retry at that limit. Deterministic request and authentication
  failures return immediately from the client.
- Agent state is checkpointed only at transaction-free strategy boundaries. Session
  archives are enumerable and resumable by stable ID; resume reopens the same archive,
  appends lifecycle/transcript events, and never reconstructs executable state by
  guessing from transcript text.
- A session title is display-only contract metadata. It may label archives and TUI
  choices but must never select commands, policy, or project behavior.
- Long user workflow documents enter through generic init context. Init must distill
  durable facts into contract comments, evidence, constraints, and executable
  plans; raw background is not itself an automatic constraint or a runtime backend.
- Contract preflight is the initial baseline evidence for the same process: a successful
  sample for optimization, or an expected failing sample for repair. Do not immediately
  repeat an expensive workload before Agent work.
- Ordinary live user input is session-scoped queued context. Every phase drains the
  same mailbox immediately before constructing its next LLM request; the queue survives
  Init-to-Agent and Agent phase transitions. Input never cancels an in-flight provider
  request, discovery tool, shell command, preflight, measurement, or validation. If it
  arrives after contract submission or while preflight is running, already-started work
  may finish, but the stale contract handoff must not proceed until Init has shown the
  new context to the LLM. Explicit controls such as `/reject` remain separate and may
  cancel the active transactional direction.
- Observer is a read-only second LLM that runs only on explicit user queries. Its
  conversation is separate from the Worker trunk. It has no project tools or
  execution/acceptance authority, and its answers and conversation history never enter
  Worker context.
- Every non-empty Observer query invokes the Observer LLM. Each request receives the
  complete direction-summary index, recent Observer query turns, bounded recent session
  evidence, and focused older evidence when available. Retrieval controls context size
  and emphasis only; no local relevance decision may bypass the model, including for an
  empty transcript, cross-language questions, or short follow-ups.

## Module boundaries

| Area | Path | Responsibility |
|---|---|---|
| Init | `eleos/engine/setup.py` | LLM exploration, contract submission, automatic preflight |
| Contracts | `eleos/projects/models.py` | Backend-agnostic immutable plan and command types |
| Validation | `eleos/projects/session_detector.py` | `SessionContract` plus contract parsing and safety checks |
| Inventory | `eleos/projects/inventory.py` | Generic files and repository metadata only |
| Measurement | `eleos/projects/command_benchmark.py` | Interpret one declared sample |
| Runtime | `eleos/projects/runtime.py` | Commands, observations, generic assertions |
| Policy | `eleos/core/agent.py` | Optimization/repair state machine and acceptance |
| User input | `eleos/core/user_input.py` | Session mailbox shared across phases |
| Observer | `eleos/core/observer.py` | Read-only answers to user queries about session evidence |
| Tools | `eleos/core/tools.py` | LLM tool schemas and generic dispatch |
| Provenance | `eleos/core/session_artifacts.py` | Durable session evidence |

Modules communicate through typed data. UI code must not own execution policy or route
ordinary input according to the current phase. Runtime must not infer project semantics.

## Prompt changes

Prompts are product behavior.

- State general intent and evidence requirements, not ecosystem recipes.
- Never mention a concrete project system as the assumed shape of a repository.
- Do not demand unavailable ideal evidence.
- Keep init, strategy, branch, verification, and consolidation responsibilities clear.
- Update parser guardrails and tests with any structured output change.
- Do not request hidden chain-of-thought.

## Editing and process safety

- Never use `run_shell` to bypass transactional source editing. Preserve pre-existing
  files outside the project root except for explicit workload side effects required by
  the user, and preserve all unrelated external state.
- Never broaden reset deletion beyond validated Eleos-owned directories.
- Keep subprocesses in process groups so cancellation terminates descendants.
- Preserve unrelated user changes.
- Use structured parsers and argv APIs instead of shell-string inference.
- Redact credential-like values from persisted errors and transcripts.
- Do not commit `.eleos` sessions, credentials, local provider configuration, generated
  source archives, or machine-specific validation records.

## Testing

```bash
python -m compileall -q eleos
python -m pytest -q
```

Test risk, not old implementation details. Required coverage includes contract schema and
safety, arbitrary free-form project labels, generic measurement phases, generic output
assertions, repair baselines, locked sampling, rollback, goal-appropriate acceptance,
provenance, queued input without in-flight cancellation, and mailbox preservation across
phase transitions.

Before finishing a change, scan production code for ecosystem-specific behavior:

```bash
rg -n -i 'projectkind|projectdetector|cleanbuild|testprotocol' eleos
```

Any result that selects behavior from a project type is a design regression.

For slow compatible providers, `ELEOS_LLM_TIMEOUT_S` may raise the inactivity timeout
and `ELEOS_LLM_TOTAL_TIMEOUT_S` may raise the total stream timeout.
Headless mode must print an init status line before inventory or provider work begins.

## Logs

Render a session into a readable HTML record:

```bash
python scripts/render_session.py \
  /path/to/project/.eleos/sessions/<session-id> \
  --output session.html
```

`transcript.jsonl` contains the chronological LLM/tool/harness stream. Other session
artifacts contain contract, benchmark, cache, lifecycle, and report state; the renderer
combines both views.
