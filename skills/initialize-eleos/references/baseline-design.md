# Mapping a Baseline Kit to Eleos

## Responsibility split

The Baseline Kit establishes a credible executable test of the requested claim. Eleos
Init turns the kit's verified evidence into a declarative contract. Automatic preflight
executes the contract and establishes the authoritative session baseline.

## Optimization mapping

### Freezing a revision

Run `python scripts/freeze_kit.py recipe.json NEW_KIT_DIR` from the skill directory.
The recipe has these fields:

- `manifest` is the manifest to publish, including the project root, handoff filename,
  real argv commands and verified project-relative artifact filenames. Use `{kit}`
  in manifest string values for the destination's absolute path.
- `files` maps kit-relative names to source files (absolute or recipe-relative).
  Include the handoff, scripts, fixtures and any evidence actually referenced.
  Copy selected inputs from a previous kit only after checking their original hashes.
- `external_sha256` optionally maps protected external inputs to their trusted
  digests. The generator verifies them before publication.
- `sources` optionally lists relevant project-relative working-tree files, including
  uncommitted or untracked source. The generator copies those bytes into
  `provenance/source/` and hashes the copies. This preserves the selected starting
  files while allowing edits in the original tree. Record the base revision and
  any relevant deletions or submodule revisions in the manifest.

The helper builds in a staging directory and publishes to a fresh destination.
It never recursively imports old session directories. Keep runtime output paths
relative to the new kit or its own measurement reset root.
On Windows, put a stateful toolchain setup in a small BOM-free batch file. For
paths with spaces, run a fixed batch filename via explicit cmd.exe argv with the
batch directory as cwd, then set the build cwd explicitly inside the batch.
Propagate the build exit status. Exercise the same argv/cwd via the contract Runner.

Require all of these before timing:

- preparation succeeds without performing the timed work;
- the requested workload and scale execute successfully;
- current-run completion or freshness evidence is present;
- observed semantic output matches the independent oracle;
- kit integrity and ordered validation pass.

Use external wall time unless the exact workload produces a meaningful numeric metric.
Keep correctness output separate from the metric. Do not invent repeat counts; Eleos
selects them after its pilot unless the user supplied one.

Do not run a separate preliminary benchmark or supply initial performance statistics. The kit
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

Preparation must preserve protected inputs even when an ordinary editable build input
becomes stale. Check transitive rebuilds, staging/copy steps, and generated dependencies
against the final integrity rules. A successful no-op preparation followed by a passing
validator does not establish that the next real rebuild will pass. Distinguish immutable
inputs from generated outputs and verify the rebuilt outputs' provenance and semantics.

Do not map a threshold from an old Eleos session or generated artifact into a new
contract merely because the same repository or component appears. Require a normative
source whose scope matches the exact metric and workload. A tolerance selected after
seeing the current result is invalid acceptance evidence.

## Launch acceptance

Before reporting completion, exercise the final candidate kit through the actual Eleos
version the user will run. Freeze the candidate manifest, handoff, scripts, fixtures,
and integrity identities first. A provisional status field is not evidence that this
launch check passed. Keep the launch report outside the hashed acceptance inputs and
pin it to the tested manifest hash rather than rewriting the manifest after success.

Use a fresh session with the intended project and provider configuration. Let the LLM
Init author and submit the contract from the kit. Allow automatic preflight to execute
normal resets, stale-input preparation checks, the full requested workload, probes,
freshness/artifact checks, and goal-appropriate validation. Do not substitute a smaller
workload, mocked provider/Runner, hand-authored contract, or copied historical baseline.
For repair, require acceptance of the bounded reproduced failure at the intended stage;
an arbitrary nonzero exit is insufficient. Preserve the requested goal.

Then verify the Agent starts with that accepted preflight evidence, finishes its normal
baseline initialization, and creates a transaction-free `ready_for_strategy` checkpoint.
Starting a server, importing the kit, seeing a proposal, or receiving a successful
contract submission is not enough. Do not immediately repeat an expensive workload to
prove startup: pass the actual preflight evidence through the normal handoff; any
additional baseline sampling is selected by Eleos itself.

For a kit-only handoff use `--headless --baseline-only` with the project, goal,
model and the manifest and handoff as context files. It exits after the real
Agent baseline checkpoint and prints the session ID. Continue the same session
with `--headless --resume ID` or select its archive in the Web console. Reuse
that evidence only while the frozen kit, source, build, workload and machine
conditions still match. Changed inputs require a fresh preflight. A user who
already requested optimization can keep the original verified session running.

On older installations, inspect supported lifecycle controls. After obtaining
the accepted config from real SetupAssistant preflight, prepare the engine, arm
`request_finish` with a launch-check reason, and run it normally. This lets baseline
initialization and its safe checkpoint complete while preventing strategy branches.
Verify the checkpoint was actually written and that no candidate ran; a finish request
alone is not success evidence. Use a supported equivalent when the interface differs.
Never monkeypatch startup, fake evidence, or treat a prompt asking the Worker not to
edit as a mechanical stop. If safe stopping or the real launch cannot be established,
report `needs-baseline-work` with the missing capability or external prerequisite.

Record session ID and archive path, Eleos version/revision when available, tested kit
manifest hash, accepted goal, preflight acceptance, Agent baseline handoff, checkpoint
phase, and safe-stop outcome. Reference the real durable artifacts; do not put credentials
or preliminary timing statistics in the handoff. This proves launch readiness, not
that the objective has already been achieved.

When the launch fails, inspect the first mechanical failure before changing anything.
Correct kit-owned commands, state handling, or protection rules only within authorized
scope, then repeat the real check against the corrected frozen kit. Do not accept a
new hash merely because a dependency changed: establish why it changed and whether
the preparation is compatible with the protected dependency policy. An equivalent
retry requires new evidence; stop with an explicit unresolved limitation when progress
depends on an unavailable external condition. Later kit changes invalidate this proof.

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
- Do real rebuilds preserve the frozen inputs and pass the final acceptance checks?
- Did this exact kit pass real Eleos preflight and reach the Agent's safe strategy
  boundary, with a session archive and manifest hash proving the handoff?

If any decisive answer is no or unknown, return `needs-baseline-work`, not a polished
launch prompt pretending the baseline exists.
