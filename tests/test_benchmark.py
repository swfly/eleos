from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from eleos.core.benchmark import BenchmarkGate, capture_benchmark_environment


class BenchmarkGateTests(unittest.TestCase):
    def test_material_stable_improvement_is_accepted(self) -> None:
        result = BenchmarkGate(0.02).compare(
            [1.00, 1.01, 0.99, 1.00, 1.00],
            [0.70, 0.71, 0.69, 0.70, 0.70],
        )
        self.assertTrue(result.accepted)
        self.assertAlmostEqual(result.speedup, 1 / 0.7)

    def test_tiny_improvement_below_policy_is_rejected(self) -> None:
        result = BenchmarkGate(0.02).compare(
            [1.00, 1.00, 1.00, 1.00, 1.00],
            [0.99, 0.99, 0.99, 0.99, 0.99],
        )
        self.assertFalse(result.accepted)
        self.assertIn("below", result.reason)

    def test_apparent_improvement_inside_noise_is_rejected(self) -> None:
        result = BenchmarkGate(0.01).compare(
            [0.80, 1.20, 0.90, 1.10, 1.00],
            [0.75, 1.15, 0.85, 1.05, 0.95],
        )
        self.assertFalse(result.accepted)
        self.assertIn("does not exceed", result.reason)

    def test_sparse_samples_use_configured_floor(self) -> None:
        self.assertFalse(BenchmarkGate(0.01).compare([1.0], [0.995]).accepted)
        self.assertTrue(BenchmarkGate(0.01).compare([1.0], [0.90]).accepted)

    def test_small_stable_improvement_is_accepted_for_progressive_mode(self) -> None:
        result = BenchmarkGate(0.0).compare(
            [1.000, 1.001, 0.999],
            [0.994, 0.995, 0.993],
        )
        self.assertTrue(result.accepted)
        self.assertAlmostEqual(result.relative_improvement, 0.006)

    def test_environment_metadata_excludes_secrets(self) -> None:
        with patch.dict(os.environ, {
            "OMP_NUM_THREADS": "4",
            "OPENAI_API_KEY": "must-not-appear",
        }):
            environment = capture_benchmark_environment()
        self.assertEqual(environment["environment"]["OMP_NUM_THREADS"], "4")
        self.assertNotIn("OPENAI_API_KEY", environment["environment"])
        self.assertIn("cpu_affinity", environment)
        self.assertIn("load_average_1m_5m_15m", environment)


if __name__ == "__main__":
    unittest.main()
