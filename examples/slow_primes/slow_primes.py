"""Deliberately slow prime summation used by the Eleos end-to-end example."""

from __future__ import annotations

import sys


def is_prime(value: int) -> bool:
    """Return whether value is prime using intentionally naive trial division."""
    if value < 2:
        return False
    for divisor in range(2, value):
        if value % divisor == 0:
            return False
    return True


def sum_of_primes(limit: int) -> int:
    """Return the sum of all prime numbers strictly below limit."""
    return sum(value for value in range(limit) if is_prime(value))


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    print(sum_of_primes(limit))


if __name__ == "__main__":
    main()
