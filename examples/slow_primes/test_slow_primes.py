from __future__ import annotations

import unittest

from slow_primes import is_prime, sum_of_primes


class SlowPrimesTests(unittest.TestCase):
    def test_prime_classification(self) -> None:
        self.assertFalse(is_prime(-1))
        self.assertFalse(is_prime(0))
        self.assertFalse(is_prime(1))
        self.assertTrue(is_prime(2))
        self.assertTrue(is_prime(97))
        self.assertFalse(is_prime(100))

    def test_known_sums(self) -> None:
        self.assertEqual(sum_of_primes(0), 0)
        self.assertEqual(sum_of_primes(2), 0)
        self.assertEqual(sum_of_primes(3), 2)
        self.assertEqual(sum_of_primes(10), 17)
        self.assertEqual(sum_of_primes(100), 1060)
        self.assertEqual(sum_of_primes(1000), 76127)


if __name__ == "__main__":
    unittest.main()
