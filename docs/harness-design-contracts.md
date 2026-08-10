# Harness design contracts

These invariants protect the credibility and extensibility of optimization and repair results.

## 1. Project semantics belong to init

- Every session has an LLM-authored `SessionContract`.
- Generic inventory supplies evidence only.
- Agent never infers or replaces commands.
- There is no static or project-specific fallback.
- Project labels never select behavior. The generic contract goal selects optimization
  or repair acceptance.
- Optimize preflight must pass one real workload and its required validations. Repair
  preflight must reproduce a bounded failure only after mechanical completion evidence
  proves the requested stage was reached.
- Important contract commands are init-probed with the same exact argv runner used by
  preflight; host-shell string probes are not treated as equivalent evidence.

## 2. Cleanup is harness-owned

- The model declares reset paths as data.
- Only dedicated `.eleos/build/...` and `.eleos/measurements/...` paths are accepted.
- Cleanup commands and project-root deletion are rejected.
- Reset occurs before every sample through the generic interpreter.

## 3. Timing and correctness are separate

- Only declared timed commands contribute to the metric.
- Preparation, output probing, and validation are outside timing.
- Exact output equality with baseline is mandatory.
- Declared fresh output paths are snapshotted after preparation; at least one file must
  be created or changed by the current timed sample before its output probe is accepted.
- Contract-defined generic assertions are additional requirements.
- Any failed assertion, output drift, timeout, or inconsistent repeated output invalidates
  timing.
- A repair baseline is diagnostic, not valid timing. A repair candidate must exit zero,
  preserve exact baseline output, and pass every required assertion.

## 4. Sampling is locked

- The harness chooses repeat count from baseline cost unless the user overrides it.
- A contract suggestion is non-binding.
- Agent tools cannot change sampling.
- Expensive experiments default conservatively from measured duration, not a project
  category.

## 5. Source changes are transactional

- The harness authorizes transactional edits across the whole project root; init does
  not infer or submit a narrower permission boundary.
- External paths remain unavailable to transactional source edits.
- Every branch begins from the same verified state.
- Failed or disproved branches roll back.
- No-net-change branches do not run expensive verification and cannot become candidates.
- Candidate replay is atomic.
- Failed consolidation restores the prior best state.

## 6. Evidence survives failure

- Hypotheses are persisted before edits.
- Accepted and rejected outcomes remain searchable.
- Invalid measurements are explicitly labeled unusable.
- Consolidation lessons feed later strategy even when integration fails.
- Current-session chronology is separate from persistent cross-session memory.

## 7. Non-target performance is protected

- Improving the objective does not authorize regressions elsewhere.
- Deliberate performance tradeoffs require explicit user authorization.
- Uncertain effects are surfaced rather than silently treated as safe.
- Extra evidence is useful but unavailable ideal benchmarks are not universally required.

## 8. Sessions are auditable

- Transcript pass boundaries distinguish LLM and harness activity.
- Tool calls identify their initiator.
- Contract, environment, samples, lifecycle, report, and cache state are archived.
- Credential-like values are redacted from persisted errors.
- Cancellation terminates child process groups, rolls back active edits, and finalizes the
  session.

## 9. Live input is session-scoped

- Ordinary user text enters one mailbox shared by init and Agent.
- The mailbox is drained immediately before the next LLM request in every phase.
- Input survives phase transitions and never cancels an active provider request, tool,
  preflight, command, measurement, or validation.
- A contract cannot cross from init into Agent without accounting for input queued
  during submission or preflight.
- Explicit controls such as `/reject` are separate from ordinary context and may cancel
  the current transactional direction.

## Change checklist

Before changing init, runtime, tools, or acceptance, verify:

1. Can a project label influence behavior?
2. Can READY bypass a validated contract and automatic preflight?
3. Can cleanup escape an Eleos-owned directory?
4. Can model input override locked sampling?
5. Can invalid correctness evidence contribute timing?
6. Can a failed branch become invisible or remain applied?
7. Can a no-op branch trigger expensive measurement?
8. Can a target improvement silently authorize another regression?
9. Does the session archive still explain every acceptance decision?
10. Is each timed sample long enough that useful work dominates process startup noise?
11. Can a repair candidate pass by swallowing, normalizing, or hiding the reproduced failure?
12. Can a timed startup failure masquerade as a later target-stage failure?
13. Can stale output from an earlier run satisfy current-sample correctness?
14. Can ordinary user input be lost at a phase boundary or cancel unrelated work?

Any intentional "yes" requires an explicit replacement contract and regression tests.
