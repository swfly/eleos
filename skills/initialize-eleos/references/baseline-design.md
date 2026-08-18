# Mapping a Baseline Kit to Eleos

## Responsibility split

The Baseline Kit establishes a credible executable test of the requested claim. Eleos
Init turns the kit's verified evidence into a declarative contract. Automatic preflight
executes the contract and establishes the authoritative session baseline.

## Optimization mapping

Require all of these before timing:

- preparation succeeds without performing the timed work;
- the requested workload and scale execute successfully;
- current-run completion or freshness evidence is present;
- observed semantic output matches the independent oracle;
- kit integrity and ordered validation pass.

Use external wall time unless the exact workload produces a meaningful numeric metric.
Keep correctness output separate from the metric. Do not invent repeat counts; Eleos
selects them after its pilot unless the user supplied one.

Do not run a preliminary benchmark or supply initial performance statistics. The kit
defines what Eleos must measure, not the measured baseline value. Eleos preflight owns
pilot timing, metric sampling, environment capture, repeat selection, and the initial
statistics used by later acceptance.

## Repair mapping

Separate three things:

1. The reproducer command reaches the target stage and exits nonzero on current code.
2. The independent oracle describes the desired semantic result without depending on
   the buggy implementation.
3. Validation requires a corrected candidate to exit zero and match that oracle.

A setup error, timeout, missing dependency, collection error, missing artifact, or
failure in an earlier stage is not a repair baseline. Failure-text assertions may
qualify the baseline stage but must not be required after the symptom is repaired.

## Repeatable state

Declare every state change between samples. Prefer Eleos-owned reset paths under
`.eleos/build/...` or `.eleos/measurements/...`. Do not delete external outputs. Use
non-destructive preparation for external state and describe any state that cannot be
reset faithfully.

User-supplied reset paths are binding and must be preserved exactly.

If untimed preparation intentionally creates warmed or retained state, describe that
state and verify that each timed sample still reaches and completes the requested work.
Freshness, completion evidence, or a workload-produced diagnostic must distinguish a
real later invocation from a cached no-op.

## Command evidence

Record every command as exact argv with project-relative cwd, required environment
additions, optional stdin, and a finite timeout. A shell probe is investigation evidence
only; it does not prove that a differently parsed argv command works.

External absolute executables and Baseline Kit paths must exist and remain stable for
session resume. Validation should verify the frozen manifest before invoking the oracle.

Map integrity and semantic validation through one non-duplicated command path per
acceptance attempt. A composite validator may verify the manifest and then invoke the
oracle. Do not also declare the same integrity checker in preparation or as a sibling
validation step unless separate checks protect demonstrably different state.

Prefer outcome constraints over implementation prescriptions. Carry a technique, API,
or internal-path ban into the contract context only when it came from the user or is
required by verified semantics, and preserve its provenance. A current-implementation
golden may supplement an independent oracle, but exact equality must not become binding
solely because it was easy to record.

Do not map a threshold from an old Eleos session or generated artifact into a new
contract merely because the same repository or component appears. Require a normative
source whose scope matches the exact metric and workload. A tolerance selected after
seeing the current result is invalid acceptance evidence.

## Readiness gate

Do not mark ready unless all answers are evidence-backed:

- Does the test traverse the requested feature path at representative scale?
- Is expected behavior derived independently from the implementation under test?
- Does every tolerance have normative provenance applicable to this exact metric and
  workload, selected independently of the current result?
- Does current code produce the goal-appropriate pass or intended failure?
- Does a negative control prove the test rejects wrong behavior?
- Does a minimal functional probe reach the intended stage and let the oracle decide?
- Are preparation, timed work, reset, completion, correctness, and validation explicit?
- Are authoritative test artifacts protected from candidate edits and integrity-checked?
- Can exact commands and paths survive a resumed session?

If any decisive answer is no or unknown, return `needs-baseline-work`, not a polished
launch prompt pretending the baseline exists.
