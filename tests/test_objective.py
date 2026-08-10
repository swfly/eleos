from __future__ import annotations

import unittest

from eleos.core.objective import parse_objective


class PerformanceObjectiveTests(unittest.TestCase):
    def test_speedup_multiplier(self) -> None:
        objective = parse_objective("2.5x speedup")
        self.assertEqual(objective.speedup, 2.5)
        self.assertTrue(objective.is_met(1.0, 0.4))
        self.assertFalse(objective.is_met(1.0, 0.5))

    def test_absolute_latency_units(self) -> None:
        objective = parse_objective("under 200ms")
        self.assertAlmostEqual(objective.max_time_s or 0, 0.2)
        self.assertTrue(objective.is_met(1.0, 0.19))
        self.assertAlmostEqual(objective.required_speedup(1.0), 5.0)

    def test_percentage_and_chinese_forms(self) -> None:
        self.assertAlmostEqual(parse_objective("50% faster").speedup or 0, 1.5)
        self.assertAlmostEqual(parse_objective("降低 20%").speedup or 0, 1.25)
        self.assertAlmostEqual(parse_objective("低于 250 毫秒").max_time_s or 0, 0.25)
        self.assertEqual(parse_objective("3倍加速").speedup, 3.0)

    def test_invalid_objective_is_not_silently_replaced(self) -> None:
        with self.assertRaises(ValueError):
            parse_objective("make it nice")


if __name__ == "__main__":
    unittest.main()
