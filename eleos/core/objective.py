"""Typed performance objective parsing and evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass


_NUMBER = r"([0-9]+(?:\.[0-9]+)?)"
_TIME_UNITS = {
    "ns": 1e-9,
    "nanosecond": 1e-9,
    "nanoseconds": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "microsecond": 1e-6,
    "microseconds": 1e-6,
    "微秒": 1e-6,
    "ms": 1e-3,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "毫秒": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "秒": 1.0,
    "m": 60.0,
    "min": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "分钟": 60.0,
}


@dataclass(frozen=True)
class PerformanceObjective:
    raw: str
    speedup: float | None = None
    max_time_s: float | None = None

    def is_met(self, baseline_s: float, best_s: float) -> bool:
        if self.max_time_s is not None:
            return best_s <= self.max_time_s
        return self.current_speedup(baseline_s, best_s) >= (self.speedup or 1.0)

    def current_speedup(self, baseline_s: float, best_s: float) -> float:
        return baseline_s / best_s if baseline_s > 0 and best_s > 0 else 1.0

    def required_speedup(self, baseline_s: float) -> float:
        if self.max_time_s is not None:
            return baseline_s / self.max_time_s if baseline_s > 0 else 1.0
        return self.speedup or 1.0

    def gap_description(self, baseline_s: float, best_s: float) -> str:
        current = self.current_speedup(baseline_s, best_s)
        if self.max_time_s is not None:
            if self.is_met(baseline_s, best_s):
                return f"ACHIEVED ({best_s:.6f}s <= {self.max_time_s:.6f}s)"
            return f"{best_s:.6f}s / <= {self.max_time_s:.6f}s needed ({current:.2f}x)"
        target = self.speedup or 1.0
        if current >= target:
            return f"ACHIEVED ({current:.2f}x >= {target:.2f}x)"
        return f"{current:.2f}x / {target:.2f}x needed"


def parse_objective(text: str) -> PerformanceObjective:
    normalized = text.strip().lower().replace(",", "")
    if not normalized:
        raise ValueError("Performance objective cannot be empty")

    speedup_match = re.search(_NUMBER + r"\s*(?:x|×|倍)", normalized)
    if speedup_match:
        speedup = float(speedup_match.group(1))
        if speedup <= 1:
            raise ValueError("Speedup objective must be greater than 1x")
        return PerformanceObjective(raw=text, speedup=speedup)

    percent_match = re.search(
        _NUMBER + r"\s*%\s*(?:faster|speedup|提升|加速|更快)", normalized
    )
    if percent_match:
        percent = float(percent_match.group(1))
        if percent <= 0:
            raise ValueError("Percentage speedup must be positive")
        return PerformanceObjective(raw=text, speedup=1.0 + percent / 100.0)

    reduction_match = re.search(
        r"(?:reduce|reduction|降低|减少)[^0-9]*" + _NUMBER + r"\s*%", normalized
    )
    if reduction_match:
        reduction = float(reduction_match.group(1)) / 100.0
        if reduction <= 0 or reduction >= 1:
            raise ValueError("Runtime reduction must be between 0% and 100%")
        return PerformanceObjective(raw=text, speedup=1.0 / (1.0 - reduction))

    unit_pattern = "|".join(
        sorted((re.escape(unit) for unit in _TIME_UNITS), key=len, reverse=True)
    )
    time_match = re.search(
        _NUMBER + rf"\s*({unit_pattern})(?![a-zA-Z])", normalized
    )
    if time_match:
        value = float(time_match.group(1))
        unit = time_match.group(2)
        if value <= 0:
            raise ValueError("Latency objective must be positive")
        return PerformanceObjective(raw=text, max_time_s=value * _TIME_UNITS[unit])

    raise ValueError(
        f"Cannot parse performance objective '{text}'. Use forms such as "
        "'2x speedup', '50% faster', or 'under 200ms'."
    )
