# Init-time session contract

`SessionContract` is the complete boundary between project understanding and mechanical
execution. The LLM authors it during init after inspecting the repository.

## Contents

`ExecutionPlan` records the target label, build inputs, expected artifacts, and
display-only metadata. Source tracking is write-driven: the transaction layer records
each file on its first actual edit or creation, so init never predicts a tracked-files
list.

`MeasurementPlan` records:

- reset files, symbolic links, or directories under dedicated Eleos-owned storage;
- untimed preparation commands;
- one or more timed commands whose durations are summed;
- an optional numeric metric command over output from the exact timed workload;
- an optional untimed correctness-output command, with optional captured timed-output
  stdin routing;
- generic completion assertions over the final timed command's stdout/stderr;
- literal output files or directories that must contain a file created or changed by
  the current timed sample;
- optional observation commands;
- a non-binding repeat suggestion;
- evidence supporting the chosen experiment.

`ValidationPlan` records ordered commands and generic assertions:

- allowed exit codes;
- required stdout/stderr substrings;
- required stdout/stderr regular expressions;
- whether failure rejects the candidate.

The contract also carries `goal`, objective, user constraints, workload description, and
a free-form `project_type` label. `goal` is either `optimize` or `repair` and selects only
the generic acceptance policy. The project label is for people and prompts only. No code
reads it to select behavior.

The serialized contract also records the effective transactional modification boundary.
For normal sessions the harness supplies the whole project root (`modifiable_roots =
["."]`); the setup LLM does not infer, narrow, or submit edit permissions. External paths
remain unavailable to transactional source edits.

## Submission and preflight

The setup LLM must call `submit_session_contract`. If schema and safety validation pass,
it presents a matching `SESSION_PROPOSAL`; the harness then starts preflight
automatically in conversational and headless modes.
Exploration, exact-command verification, and contract construction share one
evidence-driven tool loop. All init tools remain available until submission; request
counts are recorded only for audit and never force finalization. A successful
submission is rendered immediately by the harness and does not require another LLM
response.

Ordinary user input is queued in one session mailbox throughout init, preflight, and
Agent work. Each phase drains it immediately before the next LLM request. It does not
cancel work already in progress. Input received after submission or during preflight
causes init to reconsider the contract before handing control to Agent; an already
running preflight is allowed to finish first.

A textual `READY` without an accepted contract is rejected. Agent requires that exact
contract; there is no static fallback.

For `optimize`, preflight requires a successful workload, stable correctness output, and
all required validation. For `repair`, the workload is the reproducer: preflight requires
a bounded nonzero failure after declared stage-completion evidence passes, and captures
stable correctness output produced before that failure. Completion evidence is either
stdout/stderr assertions that identify the reached stage, output freshness observed from
the current sample, or both. Freshness is established by snapshotting declared literal
paths after preparation and requiring a file to be created or changed after the timed
command; Eleos does not delete external output. All preparation must succeed first;
build, deployment, completion, metric, output, and artifact failures are contract
failures rather than reproduced target failures. The user does not supply or predict an
exit code. Short repair reproducers run
twice to establish stability; expensive ones run once. A command that succeeds does not
prove a repair contract, and a timeout is never an acceptable repair baseline.

An output probe normally reads declared fresh files. When correctness is available only
in the current process output, `output_command_input` may route `timed_stdout`,
`timed_stderr`, or `timed_combined` from the final executed timed command into the output
command's stdin. This lets the probe emit a stable semantic summary without wrapping the
workload or reading stale storage.

During init, `run_contract_command` executes a proposed `CommandSpec` through the exact
same argv-to-process path used by preflight and Agent measurements. It preserves argv,
project-local cwd, inherited environment plus declared overrides, timeout, process-group
handling, optional stdin, and output capture. Declared stdin is piped verbatim to the
explicit executable and then closed. This supports stateful command processors without
embedding a fragile script inside one argv element or enabling an implicit shell.
`run_shell` remains available for host-shell exploration,
but its additional shell parsing is not evidence that a contract argv works.

After preflight, optimize candidates require correctness plus measured improvement.
Repair candidates must change the reproducer from failure to successful exit while
matching the captured output and passing required validation. Timing is diagnostic and
cannot reject an otherwise valid repair.

## Safety boundary

Commands are argv arrays with a project-local working directory and bounded timeout.
Implicit shell operators and direct cleanup commands are rejected. Reset paths must be at
least three components deep under `.eleos/build/...` or
`.eleos/measurements/...`.

Fresh output paths may be absolute external paths because freshness is a read-only
snapshot operation. They are separate from reset paths and never authorize deletion.

The LLM controls project semantics, but the harness controls deletion, process execution,
timing statistics, rollback, output provenance, comparison, and assertion evaluation.

## Sampling

The contract may suggest a repeat count as context. The harness chooses the effective
count from measured baseline cost, unless the user explicitly supplies
`--benchmark-runs`, and then locks it for the session. Model tool calls cannot override
that value.
