from __future__ import annotations

import re
import unittest

from eleos.core.conversation import Conversation
from eleos.core.prompts import build_strategize_message
from eleos.core.prompts import build_system_prompt
from eleos.core.prompts import build_branch_message


class StrategizePromptTests(unittest.TestCase):
    def test_repair_prompts_include_mechanical_failure_evidence(self) -> None:
        evidence = "failure_phase=timed\nexit_code=9\nstderr_tail:\nshutdown failed"
        strategy = build_strategize_message(
            target="app",
            workload="run app",
            objective="repair shutdown",
            baseline_time=1.0,
            best_time=1.0,
            speedup=1.0,
            gap="reproducer still fails",
            profile="none",
            file_listing="app.cpp",
            session_goal="repair",
            failure_evidence=evidence,
        )
        branch = build_branch_message(
            "repair ownership",
            session_goal="repair",
            failure_evidence=evidence,
        )

        self.assertIn(evidence, strategy)
        self.assertIn(evidence, branch)

    def test_read_only_branch_does_not_require_target_run(self) -> None:
        prompt = build_branch_message("inspect generated graph")
        normalized = re.sub(r"\s+", " ", prompt)

        self.assertIn("disproves an optimize direction", normalized)
        self.assertIn("do not call run_target", normalized)
        self.assertIn("diagnostic instrumentation", normalized)
        self.assertIn("status: diagnosed", normalized)
        self.assertIn("Candidate source changes require run_target", normalized)
        self.assertIn("Do not benchmark an unchanged tree", normalized)
        self.assertIn(
            "coordinated producer, transport, scheduler, and consumer changes",
            normalized,
        )
        self.assertIn("It ends this branch, not the session", normalized)
        self.assertIn("Only strategy may declare the whole objective BLOCKED", normalized)

    def test_strategy_treats_branch_blockers_as_direction_evidence(self) -> None:
        prompt = build_strategize_message(
            target="app",
            workload="run app",
            objective="make it faster",
            baseline_time=1.0,
            best_time=1.0,
            speedup=1.0,
            gap="more improvement required",
            profile="none",
            file_listing="main.cpp",
        )
        normalized = re.sub(r"\s+", " ", prompt)

        self.assertIn(
            "prior branch-level `blocked` outcome as evidence that one direction",
            normalized,
        )
        self.assertIn(
            "Consider materially different diagnostic and implementation paths",
            normalized,
        )

    def test_branch_prompts_explain_source_manager_owned_rollback(self) -> None:
        for goal in ("optimize", "repair"):
            prompt = build_branch_message("test one hypothesis", session_goal=goal)
            normalized = re.sub(r"\s+", " ", prompt)

            self.assertIn("SourceManager snapshots every file", normalized)
            self.assertIn("Do not manually revert or undo branch edits", normalized)
            self.assertIn("report RESULT and stop", normalized)
            self.assertIn("restore the complete pre-branch state automatically", normalized)

    def test_system_prompt_exposes_locked_measurement_policy(self) -> None:
        prompt = build_system_prompt(
            optimization_mode="build",
            measurement_repeat=2,
            minimum_improvement=0.01,
        )

        normalized = re.sub(r"\s+", " ", prompt)
        self.assertIn("measurement repeat is `2`", prompt)
        self.assertIn("configured minimum improvement of 1.00%", normalized)
        self.assertIn("Never request", prompt)
        self.assertIn("Performance Preservation", prompt)
        self.assertIn("without regressing", normalized)
        self.assertIn("trading execution performance for build speed", normalized)
        self.assertIn("state the risk", normalized)
        self.assertNotIn("representative runtime benchmark", normalized)
        self.assertNotIn("facts.md", prompt)
        self.assertNotIn("LOG_APPEND", prompt)
        self.assertIn("run_diagnostic", prompt)
        self.assertIn("only run_target does", normalized)
        self.assertIn("display metadata", normalized)
        self.assertIn("confirmed measurement and validation plans", normalized)
        self.assertNotIn("In runtime mode", prompt)
        self.assertNotIn("In build mode", prompt)

    def test_measurement_contract_survives_strategy_compaction_into_branch(self) -> None:
        measurement = (
            '{"argv":["interpreter","--quiet"],"cwd":"external/worktree",'
            '"env":{"TOOLCHAIN":"custom-location"},"timeout_s":47.5,'
            '"label":"prepare exact environment",'
            '"stdin":"initialize toolchain\\nbuild target\\n"}'
        )
        conversation = Conversation()
        conversation.add_system(build_system_prompt(measurement_plan=measurement))
        conversation.add_user("phase-local strategy investigation")

        conversation.compact("## Harness-Selected Active Hypothesis\nkeep direction")
        branch = conversation.fork(build_branch_message("implement direction"))
        prompt = "\n".join(
            str(message.get("content") or "")
            for message in branch.to_api_messages()
        )

        self.assertNotIn("phase-local strategy investigation", prompt)
        self.assertIn(measurement, prompt)
        self.assertIn("preserve the declared executable, argv, cwd, env, stdin", prompt)

    def test_branch_handoff_contains_selected_direction_once(self) -> None:
        direction = "replace the redundant traversal with the measured direct lookup"
        conversation = Conversation()
        conversation.add_system("contract")
        conversation.compact(
            "## Harness-Selected Active Hypothesis\n\n" + direction
        )

        branch = conversation.fork(build_branch_message(None))
        prompt = "\n".join(
            str(message.get("content") or "")
            for message in branch.to_api_messages()
        )

        self.assertEqual(prompt.count(direction), 1)
        self.assertIn("preceding handoff", prompt)
        self.assertIn("authoritative direction", prompt)

    def test_strategy_selects_one_evidence_backed_next_direction(self) -> None:
        prompt = build_strategize_message(
            target="tests",
            workload=None,
            objective="1.15x clean build speedup",
            baseline_time=100.0,
            best_time=90.0,
            speedup=1.11,
            gap="need 1.15x",
            profile="build target evidence",
            file_listing="CMakeLists.txt",
            project_context="CMake project",
            attempt_summaries=(
                "- #1 [falsified]: Tried unity; duplicate symbols ruled it out.\n"
                "- #2 [diagnosed]: Compiler tracing localized header parsing."
            ),
            hypothesis_history=(
                "- inconclusive: compiler launcher caching\n"
                "  Evidence: tool unavailable"
            ),
            hypothesis_ledger=(
                '[{"hypothesis_id":"h1","status":"inconclusive",'
                '"scope":"compiler launcher caching","fingerprint":"abc"}]'
            ),
            consolidation_lessons=(
                "- Combining the two candidates increased compile work."
            ),
        )

        normalized = re.sub(r"\s+", " ", prompt)
        self.assertIn("single highest-value next evidence-producing direction", normalized)
        self.assertIn("exactly one falsifiable next direction", normalized)
        self.assertIn("Shared diagnostic prerequisites", prompt)
        self.assertIn("Kind: optimize", prompt)
        self.assertIn("Kind: diagnose", prompt)
        self.assertIn("Decision rule", prompt)
        self.assertIn("attainable upper bound", normalized)
        self.assertIn("Expected impact", prompt)
        self.assertIn("Hypothesis Outcomes From This Session", prompt)
        self.assertIn("Complete Direction Summary Index", prompt)
        self.assertIn("#1 [falsified]", prompt)
        self.assertIn("#2 [diagnosed]", prompt)
        self.assertIn("Read the entire index", prompt)
        self.assertIn("compiler launcher caching", prompt)
        self.assertIn("Structured Hypothesis Ledger", prompt)
        self.assertIn('"fingerprint":"abc"', prompt)
        self.assertIn("Integration Lessons", prompt)
        self.assertIn("Combining the two candidates increased compile work", prompt)
        self.assertIn("mechanical failure is not performance evidence", normalized)
        self.assertIn("equivalent spelling is not new evidence", normalized)
        self.assertIn("Diagnosed outcomes are durable decision evidence", normalized)
        self.assertIn("Do not repeat a search, file read, diagnostic, or benchmark", normalized)
        self.assertIn("Keep mechanisms diverse", normalized)
        self.assertIn("change the mechanism level", normalized.lower())
        self.assertIn("scope proportional to the remaining gap", normalized)
        self.assertIn("After repeated low-impact local directions", prompt)
        self.assertIn("high-leverage mechanism", normalized)
        self.assertIn("scope rationale", normalized)
        self.assertIn("Scope: local|subsystem|end-to-end", prompt)
        self.assertIn("several ownership boundaries", normalized)
        self.assertIn("Do not force an edit", normalized)


if __name__ == "__main__":
    unittest.main()
