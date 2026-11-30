---
name: initialize-eleos
description: Build a trustworthy executable baseline for an Eleos optimization or repair session, including missing tests, workload drivers, independent correctness oracles, fixtures, negative controls, and a launch prompt derived from verified evidence. Use when a user asks to initialize or prepare Eleos, create a baseline or reproducer, turn a feature/performance/bug request into an Eleos session, or establish a test that does not yet exist.
---

# Initialize Eleos

Treat the executable baseline as the product. Treat the initialization prompt as a
small handoff generated from that baseline, never as a substitute for it.
Before reporting a kit ready, launch it through real Eleos Init and automatic
preflight and verify that the Agent reaches its transaction-free strategy boundary.

## Required references

Read all references before acting:

- [baseline-test-construction.md](references/baseline-test-construction.md) for building
  and challenging a missing test or oracle.
- [baseline-design.md](references/baseline-design.md) for mapping a verified Baseline
  Kit into Eleos measurement semantics.
- [output-template.md](references/output-template.md) for the concise deliverable.

## Workflow

### 1. Freeze the claim

- Select exactly one goal: `optimize` or `repair`.
- Translate the request into one observable claim about behavior, inputs, scale, and
  acceptance. Ask when expected behavior is genuinely ambiguous; do not invent it.
- Preserve the requested workload. Do not substitute a smaller input, partial stage,
  warm cache, or convenient microbenchmark without explicit authorization.
- Express constraints as required outcomes. Include a ban on an implementation
  technique, API, or internal path only when the user supplied it or verified evidence
  makes it necessary; record that provenance instead of inventing strategy restrictions.

### 2. Audit existing tests

- Trace the real feature path and inspect existing tests, fixtures, commands, outputs,
  and state transitions.
- Reuse an existing test only if it exercises the requested path, has an independent
  correctness oracle, is repeatable, and rejects relevant wrong behavior.
- Keep required validation on the critical candidate path to the smallest independent
  correctness checks that protect the stated claim. Do not make a full regression
  suite required merely because it exists; record broad or slow diagnostics as
  optional evidence when they are useful.
- Treat prior `.eleos` sessions, transcripts, manifests, prompts, reports, and other
  generated run artifacts as investigative leads only. They are not specifications and
  cannot authorize a threshold or constraint for a new workload.
- Reuse a historical threshold only when its normative source and scope apply to the
  same metric, semantics, input regime, and workload. Never relabel an old session's
  user constraint as repository policy or transplant it across workloads.
- Treat coverage or a green test suite as insufficient evidence by itself.

### 3. Construct the Baseline Kit

When no trustworthy test exists, create one. Do not stop at a test plan.

Build the smallest kit that faithfully establishes the claim:

For a new revision use [freeze_kit.py](scripts/freeze_kit.py) with the explicit
recipe described in [baseline-design.md](references/baseline-design.md#freezing-a-revision).
Capture editable source identities from the actual working tree separately from
immutable acceptance inputs. Give Init literal verified artifact paths.

- a workload driver or bounded reproducer;
- representative deterministic fixtures and state preparation;
- an oracle derived independently from the implementation under test;
- a completion/freshness signal for the current run;
- validation that compares observed behavior with the oracle;
- a manifest containing commands, expected outcomes, provenance, and file hashes.

If the workload uses an executable, library, generated file, or configured build
tree, also establish how that artifact is rebuilt after a source change. Record an
exact preparation command with its complete argv, cwd, environment, stdin, toolchain
paths, generator, and dependency prerequisites. Run that preparation command after
making a harmless source or build-input timestamp change when possible, restoring
the original timestamps afterward. Use automatic preflight's stale-input check for
this proof when it covers those inputs. Verify the resulting artifacts with the same
integrity and semantic checks used for acceptance, not just a successful build exit.
Inspect preparation side effects, including dependency rebuilds and staging copies;
a generated artifact cannot also be pinned as an immutable input if preparation
legitimately overwrites it. If a
repeatable rebuild command cannot be verified, set `status` to `needs-baseline-work`
and list the missing environment or dependency under `unresolved_limitations`; do not
hand off a kit that relies on an already-current artifact.

Never delete, move, or clean an existing project build tree while probing a baseline.
Use read-only inspection or a separate scratch directory outside the project when a
clean configuration is necessary. Eleos owns cleanup only under its validated
`.eleos/build/...` and `.eleos/measurements/...` reset paths.

Do not modify the production implementation to make the kit pass. A maintainable test
may be added to the project when appropriate, but freeze the acceptance copy or its
integrity evidence outside the Eleos project modification boundary. Use a dedicated,
durable baseline directory approved by the user; never scatter external files.

### 4. Challenge trust

- Run the exact baseline commands, not shell approximations.
- Run only the minimum functional probes needed to show that the command reaches the
  intended stage and the oracle can decide correctness. Repeat only to diagnose
  suspected state leakage or nondeterminism.
- Demonstrate discrimination with at least one negative control: corrupted expected
  output, a fake result, an invalid fixture, or a temporary mutation that the test must
  reject. Restore every temporary mutation exactly.
- Use an independent positive reference when practical. Never derive expected results
  solely by recording the implementation being tested.
- Treat a golden produced by the current implementation as regression evidence, not an
  independent oracle. Do not require bit-exact equality merely because current output
  is repeatable; use exactness only when the claim requires it, otherwise use a
  justified semantic comparison or tolerance.
- Select every tolerance from a user requirement, applicable specification, trusted
  reference, or independent error analysis before observing whether current code passes.
  Never choose or round up a threshold to admit the measured current result. If no
  defensible threshold exists, ask the user or return `needs-baseline-work`.
- For repair, prove that current code fails the intended semantic assertion at the
  intended stage, not because setup, dependency resolution, timeout, or collection
  failed.
- For optimization, prove current code passes correctness before handing measurement to
  Eleos.

Let the real preflight be the first complete functional run when it covers the
claim. Test the output probe with a valid result whose diagnostic value differs:
exact stdout must stay identical while the full diagnostic remains inspectable.
Exercise the same validator with a binding violation and require failure.
After a native crash preserve its run directory, per-process exit code, stderr
and last completed stage. Replay the failing invocation with the same inputs and
environment to distinguish a reproducible crash from an intermittent failure.
A later pass does not erase the failure; retain both records and its uncertainty.

Do not run a separate preliminary benchmark or collect performance statistics for the
prompt. The required real Eleos launch check below uses automatic preflight, which
owns the pilot, initial measurement statistics, and repeat selection.
A probe wall time may justify a finite safety timeout, but omit it from the handoff
unless it reveals a material feasibility problem.

### 5. Freeze and protect

- Record exact argv, cwd, environment additions, stdin, finite safety timeouts, semantic
  outcomes, and produced paths in the manifest. Do not store a precomputed performance
  baseline.
- Hash every acceptance script and fixture. Add an integrity check to validation.
- Separate immutable acceptance inputs from rebuildable outputs. Pin external
  dependencies only when the verified preparation preserves them; otherwise establish
  a stable dependency workflow or an appropriate source/build provenance check. Do not
  simply refresh an unexpected hash or disable integrity to make a failed kit pass.
- Provide one authoritative integrity path per acceptance attempt. Prefer one composed
  validation command that verifies protected identities and then invokes the oracle;
  do not repeat the same checker in preparation, a separate validation step, and a
  nested validation script. Keep large-input integrity work untimed and call out any
  material feasibility cost.
- Keep authoritative acceptance artifacts outside the candidate's transactional edit
  authority, or use another mechanically enforced immutable location.
- Remove secrets, machine-local noise, and unrelated state. Keep fixture seeds and
  expected outputs deterministic.

### 6. Derive the Eleos handoff

- Separate untimed preparation from the timed command.
- Identify reset state, current-sample completion/freshness, deterministic correctness
  output, optional metric extraction, and ordered validation.
- For repair, keep the independent expected semantic result separate from the failing
  reproducer output so a corrected candidate can satisfy the same oracle.
- Generate the initialization prompt from the frozen manifest and trust evidence.
- Save the prompt as `eleos-handoff.md` beside `manifest.json`, and add the small
  Web-import metadata described in [output-template.md](references/output-template.md).
  The user can then import the kit directory into Eleos Web without copying prompts
  or re-entering project and workload details. Keep commands, fixtures and oracle
  evidence in the manifest; never generate a pre-accepted SessionContract.
- Keep the prompt limited to facts needed to construct the contract. Do not copy probe
  logs or statistics into it.
- A stable accessible manifest may carry the full argv details. In that case, identify
  the exact command entries and tell Init to translate and verify them without
  replacement; do not duplicate the entire command table in the prompt.
- Include only evidence-backed outcome constraints and explicitly authorized strategy
  restrictions. Do not promote an investigator's preferred implementation into a
  binding acceptance rule.

### 7. Prove the Eleos handoff

- Launch the final candidate kit using the actual installed Eleos and the intended
  project, provider settings, workload, goal, and constraints. Use the real LLM Init,
  contract submission, automatic preflight, and Agent startup; local script success,
  a rendered proposal, or contract schema acceptance is insufficient.
- Require goal-appropriate preflight acceptance and evidence that the Agent consumed
  that baseline and reached `ready_for_strategy` with no active source transaction.
  For optimization this means successful measurement and required validation after
  real preparation, including Eleos's stale-input rebuild check when applicable.
- Stop at this safe boundary without performing production improvement work. Follow
  [baseline-design.md](references/baseline-design.md#launch-acceptance) for the supported
  lifecycle and evidence requirements; do not invent a dry-run CLI flag or bypass
  execution policy to simulate success.
- On failure, diagnose the exact phase, fix kit-owned problems within scope, and rerun
  the real launch with the corrected final kit. Do not keep retrying an unchanged
  failure, search indefinitely for historical artifacts, weaken the oracle, or change
  an optimization request into repair. Record an unavailable prerequisite as
  `needs-baseline-work` when it cannot be resolved within scope.
- Report `ready` only after controls and the real launch both pass. Save the tested
  manifest hash, Eleos session ID/archive path, accepted goal, preflight result, and
  strategy-boundary evidence. Keep this launch report separate from frozen acceptance
  inputs so recording success does not invalidate the tested kit. Any later acceptance
  input or command change invalidates the launch evidence and requires rechecking.

## Authority boundary

- Create and validate baseline tests and harness artifacts when they are missing.
- Do not implement the requested production repair or optimization.
- Do not hand-author or install a `SessionContract`, bypass Init, or claim that a local
  probe is an accepted Eleos baseline.
- Let Eleos Init verify contract commands and automatic preflight establish the session
  baseline.
