# Nsight Systems Windows CLI reference

This reference records the command-shape checks needed for Windows Nsight Systems diagnostics. It is intentionally version-aware because the CLI parser changes between releases.

## Version discovery

Run these with the same executable that will capture the workload.

```powershell
& 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2023.3.3\target-windows-x64\nsys.exe' --version
& 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2023.3.3\target-windows-x64\nsys.exe' profile --help
```

Use the installed path discovered by the environment. Do not select a different version only because its syntax is more familiar.

## Observed 2023.3.3 Windows shape

The parser accepted the option and value as separate arguments and accepted the target as the first positional argument after the options.

```powershell
& $nsys profile -t cuda -s none -o $report `
  'C:\Program Files (x86)\Microsoft Visual Studio\Shared\Python310_64\python.exe' `
  'F:\debug\...\kit.py' workload
```

The same binary produced these parser failures during a real Eleos session.

```text
profile -t=cuda ...
Illegal --trace argument '=cuda'

profile ... -- python.exe kit.py workload
option is ambiguous ...
```

The `--` token was interpreted as an incomplete long option. The `-t=cuda` token was interpreted as the value `=cuda`. Use the help output to confirm whether a newer binary accepts either spelling before using it.

## Smoke test

Use a fresh report path and a short timeout.

```powershell
$report = Join-Path $diagnosticDir 'nsys-smoke'
& $nsys profile -t cuda -s none -o $report `
  'C:\Windows\System32\cmd.exe' /c exit 0
$exit = $LASTEXITCODE
```

Record the exit code, stderr, whether the target process ran, and which report files were produced. A warning about an optional administrative trace can coexist with a usable CUDA capture. A parser error means the workload was never started.

## Full capture checklist

- Use a fresh report basename for every attempt.
- Keep the exact workload command and current working directory.
- Pass environment variables explicitly when the workload depends on them.
- Disable optional CPU sampling or context-switch tracing only when the timeline question does not require them.
- Preserve the raw report even when post-processing fails.
- Check the report with the matching `stats --help` syntax before making claims about CUDA intervals.

## Failure classification

| Stage | Evidence | Next action |
|---|---|---|
| Parser | `Illegal ... argument` or `option is ambiguous` | Re-read `profile --help` and correct tokenization |
| Target launch | Nsight starts but target exits before its first workload marker | Check executable, cwd, environment, and workload logs |
| Permission | WDDM, context-switch, or profiling privilege error | Record the unavailable detail and retain any usable capture |
| Capture | Target runs but no CUDA activity appears | Check CUDA trace mode, driver support, and process coverage |
| Post-processing | Raw report exists but stats/export fails | Preserve raw report and use matching-version tooling |
| Timeout | Nsight or target remains alive past the bound | Stop the process tree, preserve logs, and diagnose the hang |
