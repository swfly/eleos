"""Noise-aware benchmark comparison without external statistics dependencies."""

from __future__ import annotations

import datetime
import math
import os
import platform
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class BenchmarkComparison:
    accepted: bool
    baseline_median_s: float
    candidate_median_s: float
    speedup: float
    relative_improvement: float
    confidence_margin_s: float
    reason: str


class BenchmarkGate:
    """Accept improvements that clear the configured floor and observed noise."""

    def __init__(self, minimum_improvement: float = 0.0, z_score: float = 1.96) -> None:
        if minimum_improvement < 0:
            raise ValueError("minimum_improvement must be non-negative")
        self.minimum_improvement = minimum_improvement
        self.z_score = z_score

    def compare(
        self,
        baseline_samples: Sequence[float],
        candidate_samples: Sequence[float],
    ) -> BenchmarkComparison:
        baseline = [float(value) for value in baseline_samples if value > 0]
        candidate = [float(value) for value in candidate_samples if value > 0]
        if not baseline or not candidate:
            raise ValueError("Benchmark comparison requires positive timing samples")

        baseline_median = statistics.median(baseline)
        candidate_median = statistics.median(candidate)
        speedup = baseline_median / candidate_median
        relative = (baseline_median - candidate_median) / baseline_median
        margin = self._confidence_margin(baseline, candidate)

        if candidate_median >= baseline_median:
            reason = (
                f"candidate median {candidate_median:.6f}s is not faster than "
                f"{baseline_median:.6f}s"
            )
            accepted = False
        elif relative < self.minimum_improvement:
            reason = (
                f"improvement {relative * 100:.2f}% is below the configured "
                f"{self.minimum_improvement * 100:.2f}% minimum"
            )
            accepted = False
        elif len(baseline) >= 3 and len(candidate) >= 3:
            mean_difference = statistics.mean(baseline) - statistics.mean(candidate)
            accepted = mean_difference > margin
            reason = (
                f"mean difference {mean_difference:.6f}s "
                f"{'exceeds' if accepted else 'does not exceed'} "
                f"the {self.z_score:.2f}x noise margin {margin:.6f}s"
            )
        else:
            # A single sample has no noise estimate.  Expensive workloads use
            # this path by default; use the caller's configured floor rather
            # than silently imposing a 5% hurdle.
            accepted = relative >= self.minimum_improvement
            reason = (
                f"only {len(baseline)}/{len(candidate)} sample(s); requiring "
                f"{self.minimum_improvement * 100:.2f}% improvement"
            )

        return BenchmarkComparison(
            accepted=accepted,
            baseline_median_s=baseline_median,
            candidate_median_s=candidate_median,
            speedup=speedup,
            relative_improvement=relative,
            confidence_margin_s=margin,
            reason=reason,
        )

    def _confidence_margin(
        self, baseline: Sequence[float], candidate: Sequence[float]
    ) -> float:
        if len(baseline) < 2 or len(candidate) < 2:
            return 0.0
        baseline_variance = statistics.variance(baseline)
        candidate_variance = statistics.variance(candidate)
        standard_error = math.sqrt(
            baseline_variance / len(baseline)
            + candidate_variance / len(candidate)
        )
        return self.z_score * standard_error


def _format_cpu_set(cpus: list[int]) -> str:
    ranges: list[str] = []
    for cpu in cpus:
        if not ranges or int(ranges[-1].split("-")[-1]) + 1 != cpu:
            ranges.append(str(cpu))
        elif "-" in ranges[-1]:
            start = ranges[-1].split("-", 1)[0]
            ranges[-1] = f"{start}-{cpu}"
        else:
            ranges[-1] = f"{ranges[-1]}-{cpu}"
    return ",".join(ranges)


def capture_benchmark_environment() -> dict[str, Any]:
    """Capture non-secret host state relevant to timing interpretation."""
    affinity: str | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = _format_cpu_set(sorted(os.sched_getaffinity(0)))
        except OSError:
            pass
    load_average: list[float] | None = None
    try:
        load_average = [round(value, 4) for value in os.getloadavg()]
    except (AttributeError, OSError):
        pass

    governors: set[str] = set()
    for path in Path("/sys/devices/system/cpu").glob(
        "cpu[0-9]*/cpufreq/scaling_governor"
    ):
        try:
            governors.add(path.read_text(encoding="utf-8").strip())
        except OSError:
            continue

    environment_names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PYTHONHASHSEED",
    )
    return {
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "load_average_1m_5m_15m": load_average,
        "scaling_governors": sorted(governors),
        "environment": {
            name: os.environ[name]
            for name in environment_names
            if name in os.environ
        },
    }
