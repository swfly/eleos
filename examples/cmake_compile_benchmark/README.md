# CMake/C++ clean-build benchmark

This fixture measures a full Release build of a moderately complex generated
C++20 project. The build contains two static component libraries, an
orchestration library, an executable, 40 generated translation units, and a
template-heavy shared model header.

`compile_benchmark.py` removes its private build tree before every sample,
configures CMake, builds the executable, and prints only the executable's
deterministic checksum. This makes Eleos's target wall time represent clean
compile latency while retaining exact-output correctness verification.

Run one measurement:

```bash
python compile_benchmark.py
```

Run Eleos from the repository root:

```bash
python -m eleos --headless \
  --mode build \
  --target compile_bench \
  --objective "1.5x clean CMake build speedup using build parallelism, CMake unity builds, or precompiled headers" \
  --constraint "preserve program output and CTest behavior" \
  --constraint "do not add third-party dependencies" \
  --benchmark-runs 1 \
  --min-improvement-percent 5 \
  --model anthropic/claude-haiku-4-5-20251001 \
  examples/cmake_compile_benchmark
```

Set `ANTHROPIC_API_KEY` and `ANTHROPIC_API_BASE` in the environment before
starting Eleos. Build mode performs a clean configure/build for every timing
sample and runs `compile_bench` plus CTest outside the timed region for
correctness. `compile_benchmark.py` remains available as a standalone benchmark
driver, but Eleos no longer requires it.

## Measured result

Measured on 2026-07-23 with GCC 11.4, CMake 4.3.1, Ninja 1.13, and the
`anthropic/claude-haiku-4-5-20251001` provider model:

| State | Clean build | Speedup |
|---|---:|---:|
| Original fixture | 51.4940s | 1.00x |
| C++ template/header simplification | 38.1956s | 1.35x overall |
| CMake unity build | 4.4564s | 11.55x overall |

The final Eleos acceptance comparison was `38.2048s -> 4.4564s` (`8.60x` for
that optimization pass). Every candidate emitted the same deterministic
`compile-benchmark-ok` checksum; rejected candidates were rolled back.
