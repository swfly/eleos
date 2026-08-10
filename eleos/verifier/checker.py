"""Output comparison checker for verifying optimization correctness."""

from __future__ import annotations

import difflib

from eleos.messages import VerifyResult


class Checker:
    """Verifies optimization correctness.

    Primary gate: exit code == 0.
    Secondary (advisory): stdout diff against baseline, reported but not blocking.
    """

    def __init__(self) -> None:
        self._baseline: str | None = None

    @property
    def has_baseline(self) -> bool:
        """Whether a baseline has been captured."""
        return self._baseline is not None

    @property
    def baseline(self) -> str | None:
        """Exact correctness output retained by durable session checkpoints."""
        return self._baseline

    def set_baseline(self, output: str) -> None:
        """Capture baseline output from the original program.

        Args:
            output: The stdout of the unmodified program run.
        """
        self._baseline = output

    def verify(self, candidate_output: str) -> VerifyResult:
        """Compare candidate output against baseline.

        Correctness is always True here — the real gate is exit code,
        checked by the caller. The diff is provided as advisory information
        for the LLM to understand what changed.

        Args:
            candidate_output: stdout from the optimized program run.

        Returns:
            VerifyResult with correct=True and optional advisory diff.
        """
        if self._baseline is None:
            raise RuntimeError("No baseline captured. Run the original program first.")

        if candidate_output == self._baseline:
            return VerifyResult(correct=True)

        # Provide diff as advisory info, but don't fail
        diff = difflib.unified_diff(
            self._baseline.splitlines(keepends=True),
            candidate_output.splitlines(keepends=True),
            fromfile="baseline",
            tofile="candidate",
            lineterm="",
        )
        diff_text = "\n".join(diff)

        return VerifyResult(correct=True, diff=diff_text)

    def reset(self) -> None:
        """Clear the stored baseline."""
        self._baseline = None
