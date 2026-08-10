from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from eleos.core.agent import Agent
from eleos.core.conversation import ToolCall
from eleos.engine.setup import SetupAssistant
from eleos.projects import SessionContract


def command(*argv: str, label: str) -> dict:
    return {"argv": list(argv), "label": label}


class RepairSessionIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_preflight_becomes_verified_repair_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "app.py"
            source.write_text(
                """\
from pathlib import Path

def shutdown_device():
    if True:
        raise RuntimeError("device backend still owns live resources")

result = Path(".eleos/measurements/lifecycle/result.txt")
result.parent.mkdir(parents=True, exist_ok=True)
result.write_text("frame-hash=stable", encoding="utf-8")
shutdown_device()
""",
                encoding="utf-8",
            )
            payload = {
                "target": "app.py shutdown lifecycle",
                "project_type": "application with an explicit resource lifecycle",
                "mode": "runtime",
                "goal": "repair",
                "workload": "run app.py and complete resource shutdown",
                "objective": "make shutdown exit successfully after preserving completed work",
                "modifiable_roots": ["app.py"],
                "constraints": ["preserve the completed frame hash"],
                "build_inputs": ["app.py"],
                "artifacts": [],
                "validation_steps": [{
                    "command": command(
                        sys.executable,
                        "-m",
                        "py_compile",
                        "app.py",
                        label="validate edited source",
                    ),
                    "purpose": "require valid source after the lifecycle repair",
                    "required": True,
                    "allowed_exit_codes": [0],
                }],
                "measurement": {
                    "description": "resource shutdown reproducer",
                    "reset_paths": [".eleos/measurements/lifecycle"],
                    "prepare_commands": [],
                    "timed_commands": [command(
                        sys.executable,
                        "app.py",
                        label="reproduce shutdown failure",
                    )],
                    "output_command": command(
                        sys.executable,
                        "-c",
                        (
                            "from pathlib import Path; "
                            "print(Path('.eleos/measurements/lifecycle/result.txt')"
                            ".read_text(encoding='utf-8'))"
                        ),
                        label="read completed semantic output",
                    ),
                    "fresh_output_paths": [
                        ".eleos/measurements/lifecycle"
                    ],
                    "completion_assertions": {
                        "stderr_contains": [
                            "device backend still owns live resources"
                        ]
                    },
                    "suggested_repeats": 0,
                    "evidence": [
                        "the reproducer writes completed semantic output before shutdown"
                    ],
                },
                "rationale": (
                    "The current process completes its semantic work and then fails in "
                    "resource shutdown; successful exit is the repair criterion."
                ),
            }
            contract = SessionContract.from_dict(root, payload)
            assistant = SetupAssistant(root)
            report = assistant.inventory.describe(contract.plan)

            evidence = await assistant._preflight_detector(report)

            self.assertTrue(evidence.expected_failure)
            self.assertNotEqual(evidence.measurement.exit_code, 0)
            self.assertEqual(evidence.measurement.failure_phase, "timed")
            self.assertEqual(evidence.measurement.stdout.strip(), "frame-hash=stable")
            self.assertIn(
                "device backend still owns live resources",
                evidence.measurement.execution_log,
            )

            agent = Agent(
                target=contract.plan.target,
                project_dir=root,
                session_contract=contract,
                initial_baseline=evidence.measurement,
            )
            agent._update_state = _async_noop
            agent._log = _async_noop
            agent._events.emit = _async_noop
            observed = await agent._observe()
            self.assertTrue(observed)
            recorded = json.loads(
                (agent._artifacts.session_dir / "preflight.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(recorded["baseline_evidence"]["expected_failure"])
            self.assertEqual(
                recorded["baseline_evidence"]["exit_code"],
                evidence.measurement.exit_code,
            )
            self.assertEqual(recorded["baseline_evidence"]["failure_phase"], "timed")

            agent._source_manager.begin_branch("repair")
            try:
                edit = await agent._executor.execute(ToolCall(
                    id="repair-edit",
                    name="edit_file",
                    arguments={
                        "path": "app.py",
                        "search": "    if True:\n",
                        "replace": "    if False:\n",
                    },
                ))
                self.assertEqual(edit, "OK")
                result = json.loads(await agent._executor._run_target())
            finally:
                agent._source_manager.end_branch()

            self.assertEqual(result["exit_code"], 0)
            self.assertTrue(result["stdout_matches_baseline"])
            self.assertTrue(result["tests_passed"])
            self.assertTrue(result["verification_passed"])


async def _async_noop(*_args, **_kwargs) -> None:
    return None


if __name__ == "__main__":
    unittest.main()
