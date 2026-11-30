---
name: nsight-profiling
description: Use NVIDIA Nsight Systems for Windows CUDA timeline diagnostics, with version-aware command construction, smoke tests, exact workload capture, and failure classification. Apply when a performance investigation needs CUDA API, synchronization, launch-gap, or kernel timeline evidence.
---

# Nsight profiling

Use this skill when a performance investigation needs a CUDA timeline from NVIDIA Nsight Systems. The result is diagnostic evidence for deciding which mechanism to investigate. It does not replace the project's declared workload, validation, or candidate acceptance measurement.

## Workflow

1. Locate the exact executable and record its version with `nsys --version`. Read `nsys profile --help` from that same executable before constructing a command.
2. Derive option spelling and value syntax from that help output. Keep options before the target executable. Treat the target executable and each argument as separate command arguments.
3. Run a short parser and launch smoke test with a harmless process such as `cmd.exe /c exit 0`. Use a bounded timeout and a fresh report path. Confirm that the target process started and that Nsight created or explicitly reported its output.
4. Capture the exact declared workload after the smoke test succeeds. Preserve its executable, arguments, working directory, environment, input files, and timing boundary. Put reports and auxiliary output under the session diagnostic directory.
5. Inspect the report with the matching Nsight CLI or GUI tools. Verify that the report contains CUDA activity, target-process activity, and enough timeline coverage for the decision being asked. Record launch counts, stream intervals, synchronization waits, and GPU-active time only when the report actually contains them.
6. Classify failures by stage. A parser error requires correcting the command. A target-launch failure requires checking executable paths and environment. A permission or driver error requires recording the missing capability. A report-generation or post-processing failure requires preserving the raw capture and retrying only after identifying the cause.

## Windows command rules

- Nsight Systems versions use different command parsers. A command copied from current Linux or Windows documentation may be invalid for an older installed binary.
- The installed Nsight Systems 2023.3.3 Windows CLI was verified to accept space-separated options such as `profile -t cuda -s none -o <report> <target> <args>`. It rejected `--` as an application separator, `--trace=cuda`, and `-t=cuda` during the same investigation. Confirm the installed version and help output before reusing this form.
- Do not declare the environment blocked after a parser error. First retry with the exact spelling and positional layout shown by that binary's help.
- CPU context-switch and WDDM detail switches can require administrative privileges. A missing privilege limits that evidence source and should be recorded separately from a failure to launch the workload.
- Use `--cpuctxsw none` or the equivalent help-documented form when CPU context-switch tracing is unnecessary and the binary supports it. Keep CUDA tracing enabled for CUDA timeline questions.
- A successful parser smoke test proves command compatibility only. It does not prove that the target workload can be captured or that the report has usable CUDA attribution.

## Evidence and safety

- Use `run_shell` for the full host command when the workflow requires an external Nsight executable. Archive stdout, stderr, the complete command, exit code, timeout, and report path.
- Use diagnostic output to choose the next investigation. Do not treat a profiler report as candidate acceptance evidence.
- Do not edit source files to make a profiler capture possible. Transactional source changes belong to a separate hypothesis branch.
- Stop a capture after its declared timeout and preserve the raw artifacts. Retry after a concrete diagnosis, such as a corrected option form or a missing privilege.

For version-specific Windows syntax and failure examples, read [references/windows-cli.md](references/windows-cli.md).
