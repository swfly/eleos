# Constructing a Trustworthy Baseline Test

## Start from the claim, not the implementation

Extract expected behavior from user requirements, specifications, protocol rules,
documented examples, independently calculable invariants, or a trusted reference. When
none exists, ask the user to resolve the semantic ambiguity.

Do not use the current implementation's output as the sole expected result. A golden
file produced only by the system under test preserves its bugs.

## Establish authority and scope

Treat prior `.eleos` sessions, transcripts, prompts, manifests, reports, benchmark
records, and generated acceptance artifacts as leads to inspect, not normative sources.
A constraint described as user-supplied in an old session remains scoped to that request
unless the user explicitly makes it reusable. Do not rename historical session policy as
repository or product policy.

Before reusing any test threshold, verify that its source applies to the same quantity,
comparison method, inputs, scale, resolution, sampling regime, state, and user-visible
claim. Similar names or use of the same component are insufficient. Record the exact
source and applicable scope.

## Choose an oracle

Use the strongest practical independent oracle:

1. a normative expected result from a specification;
2. a small obviously correct reference model using a different implementation path;
3. comparison with a trusted external implementation;
4. algebraic, metamorphic, round-trip, conservation, or ordering invariants;
5. reviewed golden fixtures with explicit provenance.

Combine oracles when one signal is weak. Keep performance measurements out of semantic
correctness decisions.

A frozen output from the current implementation can guard against accidental regression,
but it is not independent evidence of correctness. Pair it with an independent oracle
and constrain only fields whose exact stability is part of the requested behavior.
When harmless representation or ordering changes are valid, use a user-, specification-,
or reference-justified semantic comparison or tolerance instead of bit-exact equality.

Choose a numeric threshold before running the current implementation against the oracle.
Derive it from an applicable requirement, trusted reference, or independent error bound;
never select it by observing the current error and rounding upward until the baseline
passes. If the authoritative threshold fails, the optimization baseline is not ready.
Investigate the oracle or ask the user rather than silently weakening acceptance.

## Exercise the real path

Drive the same entry point, input form, state, scale, and side effects requested by the
user. A unit-level oracle may help calculate expected output, but the acceptance command
must still traverse the target integration path when the request concerns that path.

Separate setup from execution. Bound external activity and make fixture identities and
random seeds explicit.

## Prove discrimination

A test is not trustworthy merely because it passes or reproduces a failure. Show that it
can reject plausible wrong behavior.

Use at least one recoverable negative control:

- feed a deliberately corrupted observed result to the comparator;
- use a fake adapter returning a plausible but incorrect value;
- alter a copied fixture or expected value;
- apply a temporary source mutation inside a transaction, run the test, then restore it;
- omit a required side effect and verify the freshness/completion check fails.

Prefer controls related to likely implementation mistakes. Record the rejected outcome
and restore all temporary changes exactly. Never leave a mutation in the project.

Use a positive control or trusted reference when practical to show that the harness can
accept correct behavior, not only reject everything.

## Build the Baseline Kit

Use a dedicated durable directory outside the Eleos project modification root unless a
mechanically protected harness location already exists. Keep the layout small:

```text
baseline-kit/
  manifest.json
  run-workload.<ext>
  oracle.<ext>
  fixtures/
  expected/
```

The concrete files depend on the project. Do not create placeholder files.

The manifest should contain:

- schema/version and creation timestamp;
- project root and target claim;
- optimize or repair goal;
- exact commands and timeouts;
- fixture provenance and deterministic seeds;
- expected outcomes and oracle rationale;
- exact threshold provenance and workload scope where a tolerance is used;
- SHA-256 hashes for acceptance scripts, fixtures, and expected data;
- minimal functional probe observations;
- positive and negative control observations;
- provenance for every non-obvious acceptance or implementation constraint;
- unresolved limitations.

Add one authoritative validation path that verifies these hashes and then applies the
oracle. Do not invoke the same integrity checker through multiple command entries or
again inside an already composed validator. Large protected inputs may make hashing
materially expensive; keep it untimed, execute it no more than once per acceptance
attempt, and report a feasibility risk rather than weakening a binding identity check.
If a useful test also belongs in the project test suite, add it there and freeze a copy
or hash outside the candidate edit boundary. The externally protected kit remains
acceptance authority.

## Repair-specific construction

Make the current implementation fail for the requested semantic reason. Emit enough
structured evidence to distinguish that failure from harness setup problems.

Keep the desired result in the independent oracle. Do not make the failure message the
only correctness output: it should disappear after repair. A repaired run must reach
successful completion and match the same independent oracle.

## Optimization-specific construction

Require the current implementation to pass the oracle and validation. Ensure the timed
command will perform the requested work on each Eleos sample; detect stale or cached
no-op execution with completion or fresh-output evidence.

When the requested workload is intentionally a later identical invocation, record the
state established by earlier untimed invocations and prove that the timed invocation
still performs the complete target work. Do not describe an intentional warmed state as
a no-op merely because caches are populated.

Do not make the workload cheaper to reduce test time. Report an unaffordable faithful
workload as a constraint rather than silently changing it.

Stop local probing after functional validation; do not run a separate preliminary
benchmark or summarize timing statistics. Complete the real Eleos launch acceptance
in [baseline-design.md](baseline-design.md#launch-acceptance) before reporting the kit
ready. Its automatic preflight establishes the initial measurement.
