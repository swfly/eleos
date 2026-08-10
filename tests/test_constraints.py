from __future__ import annotations

import unittest

from eleos.core.constraints import format_constraints, normalize_constraints


class ConstraintFormattingTests(unittest.TestCase):
    def test_normalization_removes_placeholders_and_preserves_order(self) -> None:
        self.assertEqual(
            normalize_constraints((
                " preserve ABI ",
                "none",
                "preserve ABI",
                "max 8 jobs",
                "",
            )),
            ("preserve ABI", "max 8 jobs"),
        )

    def test_prompt_format_has_explicit_empty_state(self) -> None:
        self.assertEqual(format_constraints(()), "- No additional constraints.")
        self.assertEqual(
            format_constraints(("preserve ABI", "max 8 jobs")),
            "- preserve ABI\n- max 8 jobs",
        )


if __name__ == "__main__":
    unittest.main()
