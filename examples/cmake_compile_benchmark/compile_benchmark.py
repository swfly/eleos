"""Measure a clean CMake/C++ build and emit only deterministic program output."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / ".eleos" / "compile-benchmark-build"


def run_checked(command: list[str]) -> None:
    result = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)


def main() -> None:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)

    generator = ["-G", "Ninja"] if shutil.which("ninja") else []
    run_checked([
        "cmake",
        "-S",
        str(ROOT),
        "-B",
        str(BUILD_DIR),
        *generator,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=OFF",
    ])
    run_checked([
        "cmake",
        "--build",
        str(BUILD_DIR),
        "--target",
        "compile_bench",
        "--parallel",
        os.environ.get("ELEOS_COMPILE_JOBS", "1"),
    ])

    executable = BUILD_DIR / ("compile_bench.exe" if os.name == "nt" else "compile_bench")
    result = subprocess.run(
        [str(executable)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    sys.stdout.write(result.stdout)


if __name__ == "__main__":
    main()
