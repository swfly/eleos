# Build optimization example

This page describes a common clean-build optimization request. It is an example of the
generic contract architecture, not a built-in adapter or project detector. The same
contract fields and interpreter apply to any build workflow.

```bash
python -m eleos --headless \
  --mode build \
  --target my_app \
  --objective "2x clean build speedup" \
  --constraint "preserve the public ABI" \
  --constraint "do not change compiler or language standard" \
  --constraint "use at most 8 build jobs" \
  ./my-project
```

`--target` and `--mode` are context for init; neither selects implementation behavior.
The init LLM inspects the repository, determines the actual build and validation
commands, verifies important argv forms with `run_contract_command`, and submits a
`SessionContract`.

For a clean-build metric, the contract normally expresses:

- a dedicated reset path under `.eleos/build/...`;
- untimed preparation needed before the measured build;
- the exact configure/build commands inside `measurement.timed_commands`;
- literal expected artifacts;
- a deterministic correctness-output probe;
- required validation commands and generic result assertions.

The harness, not the init LLM, supplies transactional edit authority for the whole
project root. External paths remain outside the source-edit boundary.

The harness renders the submitted proposal and starts preflight automatically. There is
no confirmation round. The harness then selects and locks the repeat count and candidate
timeout from measured baseline cost unless the user supplied explicit overrides.

Plain TUI input remains available while init, preflight, and Agent work run. It is queued
for the next LLM request without cancelling the active command or measurement. `/reject`
is the separate control for cancelling and rolling back the current Agent direction.

## Architectural boundary

- Init owns project understanding and contract construction.
- `SessionContract` owns executable build, measurement, validation, and modification
  boundaries as data.
- The generic runtime interprets those commands and assertions without knowing the
  build system.
- The transaction layer discovers edited source files from actual writes.
- `Runner` owns process groups, timeouts, decoding, and output capture.
- Agent proposes and tests changes but cannot replace the accepted contract.

Adding another build workflow must not add an adapter, project enum, or label-driven
branch. If the existing contract cannot describe a needed capability, extend the
generic contract and interpreter.

## Render a session

```bash
python scripts/render_session.py \
  ./project/.eleos/sessions/<session-id> \
  --output ./artifacts/session.html
```

The renderer combines the immutable transcript with contract, preflight, benchmark,
lifecycle, cache, and report artifacts. It does not call the model or create a session.
