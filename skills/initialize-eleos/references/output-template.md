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

State whether the prompt is ready to paste into the Eleos TUI or pass as a UTF-8
`--context-file`. End with:

```text
Eleos Init and automatic preflight remain authoritative for the executable contract and baseline.
```
