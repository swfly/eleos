# Required Output

Keep the response artifact-first and concise.

## 1. Baseline Kit

```text
Status: ready | needs-baseline-work
Goal: optimize | repair
Project root: <absolute path>
Kit path: <durable protected path or not-created>
Claim: <one observable acceptance claim>
```

List created files and the manifest hash. When the kit is incomplete, state the exact
missing semantic fact or executable evidence; do not compensate with general advice.

## 2. Trust evidence

Report only decisive observations:

```text
Real feature path: verified | unverified - <evidence>
Oracle independence: verified | unverified - <provenance>
Threshold authority: verified | not-applicable | unverified - <source and exact scope>
Current behavior: pass | intended-failure | invalid-baseline - <evidence>
Functional probe: pass | fail - <intended stage and semantic result>
Negative control: pass | fail - <wrong behavior rejected>
Positive control: pass | unavailable - <correct behavior accepted>
Integrity check: pass | fail - <manifest/hash command>
Rebuild acceptance: pass | fail | unavailable - <stale input, actual rebuild and subsequent integrity/semantic result>
Eleos launch: pass | fail | unavailable - <session ID/archive, tested manifest hash, accepted goal and preflight result>
Agent handoff: verified | unverified - <baseline consumed, ready_for_strategy checkpoint and safe stop before candidate edits>
```

## 3. Executable commands

For each preparation, workload/reproducer, oracle, integrity, and validation command:

```text
Purpose: <purpose>
argv: ["executable", "arg1", "arg2"]
cwd: <project-relative or explicit external directory>
env: {<required additions only>}
stdin: <null or bounded description>
timeout_s: <finite value>
observed: <exit status, decisive redacted output, produced paths>
```

Report semantic outcomes only. Exclude elapsed-time samples, averages, variance,
percentiles, repeat-count recommendations, machine statistics, and preliminary metric
values. Eleos collects those during preflight.

For every preparation command that produces or refreshes a workload artifact, include
the complete rebuild environment and prerequisites. A command that only succeeds
because an existing build tree is current is not sufficient; state the generator,
compiler/toolchain, package configuration, and required executable paths. If this
cannot be verified, report `status: needs-baseline-work` and name the missing fact.
Record transitive rebuild/staging effects and how frozen dependency identities survive
them. Build exit zero alone is insufficient evidence of post-rebuild acceptance.

Show one authoritative integrity-validation path. When one validation command already
performs integrity checking and invokes the oracle, do not list the nested checker again
as preparation or a sibling validation command.

## 4. Eleos initialization prompt

Generate this section only from verified kit evidence. Include:

- exactly one goal and target claim;
- the workload path, inputs, scale, preparation, and timed boundary;
- protected kit and integrity-validation commands;
- reset state and current-run completion/freshness evidence;
- the independent correctness oracle and required validation;
- optional broad diagnostics separately, when their cost is material and they are not
  needed to protect every candidate;
- binding outcome constraints, provenance-backed implementation restrictions, and
  material unresolved limitations;
- an instruction not to narrow the workload and to let preflight establish the
  authoritative baseline.

Do not copy the Baseline Kit manifest, probe logs, or statistics into the prompt. Include
only exact executable facts and semantic acceptance requirements needed by Init.
The prompt may reference exact command entries in an accessible, stable manifest instead
of copying their full argv, but it must identify those entries and require Init to verify
and translate them without inventing replacements.

Do not turn the baseline author's implementation preference into an acceptance
constraint. Label a current-implementation golden as regression evidence, and state any
bit-exact requirement only when exactness is part of the verified claim.
Include a numeric tolerance only with its normative source and applicable workload scope.
Never cite an old Eleos session, generated manifest/prompt, or the observed current error
as authority for a new threshold.

Do not include a prebuilt `SessionContract`, credentials, or unverified commands stated
as fact.

## 5. Handoff

When the launch proof produced a resumable baseline, give its session ID and
resume action first. Starting from the kit directory creates a new contract
and runs preflight again.

Save the initialization prompt as UTF-8 `eleos-handoff.md` in the protected kit
directory, alongside `manifest.json`. Add these top-level manifest fields for the
local Web console (other command/evidence fields remain free-form):

```json
{
  "schema": "eleos-baseline-kit/v1",
  "project_root": "<absolute source project path>",
  "goal": "optimize or repair",
  "objective": "<measurable user objective, not an invented default>",
  "status": "ready or needs-baseline-work",
  "handoff_file": "eleos-handoff.md",
  "unresolved_limitations": []
}
```

Use one actual value for `goal` and `status`, not the alternatives shown above.
Record exact command entries, finite timeouts, dependencies and required external
state, workload scope, untimed preparation, reset paths, completion/freshness signals,
oracle provenance, a single integrity-validation path, hashes, and functional/control
observations in the same manifest. Include evidence-backed binding constraints with
their sources. An incomplete kit must list the concrete missing facts or prerequisites
under `unresolved_limitations`; do not label it ready. Keep credentials and preliminary
performance samples out of both files. Avoid a circular manifest/self hash dependency.

Before reporting `ready`, run the real Eleos launch check described in
[baseline-design.md](baseline-design.md#launch-acceptance). Save its evidence separately
from frozen acceptance inputs, tied to the exact tested manifest hash. Include the
session ID/archive path, preflight acceptance, and Agent `ready_for_strategy` checkpoint
in the final report. Report how execution stopped before candidate edits. A provisional
manifest status, local script pass, or accepted proposal cannot replace this evidence.
If the launch fails or cannot be executed, report `needs-baseline-work` and the precise
phase or prerequisite; do not report the optimization package complete.

The Web importer reads these fields for display and passes the original manifest and
handoff to Init as evidence. `ready` is the kit author's claim, not a bypass for Init
or preflight. Existing free-form manifests and standalone UTF-8 handoffs also work.
Only the small manifest and handoff enter initial context; reference larger evidence
and fixtures by stable paths for discovery. Keep their combined size below 512 KiB.

Tell the user to enter the kit directory or manifest path under **优化包**, click
**读取**, then **开始任务**. Also state whether the prompt is ready to paste into the
Eleos TUI or pass as a UTF-8 `--context-file`. End with:

```text
Eleos Init and automatic preflight remain authoritative for the executable contract and baseline.
```
