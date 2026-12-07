from __future__ import annotations

import re
import unittest

from eleos.core.prompts import build_kickoff_message, build_system_prompt


class PromptTests(unittest.TestCase):
    def test_repair_kickoff_includes_mechanical_failure_evidence(self) -> None:
        evidence = "failure_phase=timed\nexit_code=9\nstderr_tail:\nshutdown failed"
        kickoff = build_kickoff_message(
            target="app",
            workload="run app",
            objective="repair shutdown",
            baseline_time=1.0,
            best_time=1.0,
            gap="reproducer still fails",
            project_context="C++ target",
            file_listing="app.cpp",
            session_goal="repair",
            failure_evidence=evidence,
        )

        self.assertIn("Active Session (Repair)", kickoff)
        self.assertIn(evidence, kickoff)

    def test_system_prompt_exposes_safety_boundaries_and_locked_policy(self) -> None:
        prompt = build_system_prompt(
            optimization_mode="build",
            measurement_repeat=2,
            trial_timeout_s=180.0,
            minimum_improvement=0.01,
        )
        normalized = re.sub(r"\s+", " ", prompt)

        self.assertIn("Harness Safety Boundary", prompt)
        self.assertIn("revert_edits", prompt)
        self.assertIn("Only `run_target()` establishes verified correctness", normalized)
        self.assertIn("measurement repeat: `2`", normalized)
        self.assertIn("180.0s", prompt)
        self.assertIn("1.0%", prompt)
        self.assertIn("display metadata only", normalized)
        self.assertIn("Session State Ledger", prompt)
        self.assertNotIn("In runtime mode", prompt)
        self.assertNotIn("In build mode", prompt)

    def test_kickoff_includes_baseline_log_and_context(self) -> None:
        kickoff = build_kickoff_message(
            target="tests",
            workload="run benchmark",
            objective="1.5x speedup",
            baseline_time=60.0,
            best_time=60.0,
            gap="1.5x remaining",
            project_context="Project context details",
            file_listing="src/hot.cpp",
            baseline_log_path=".eleos/sessions/s1/preflight-execution.log",
        )

        self.assertIn("60.0000s", kickoff)
        self.assertIn("preflight-execution.log", kickoff)
        self.assertIn("Project context details", kickoff)
        self.assertIn("src/hot.cpp", kickoff)


if __name__ == "__main__":
    unittest.main()
