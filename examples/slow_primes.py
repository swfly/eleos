"""A deliberately slow program for testing Eleos.

Computes the sum of primes up to N using a naive trial division approach.
There are several obvious optimization opportunities:
1. Trial division checks all numbers up to n (should be sqrt(n))
2. Checks even numbers (skip them)
3. No caching of previously found primes
4. Rebuilds prime list from scratch for each check

Usage:
    python slow_primes.py 10000

Expected output for 10000:
    5736396
"""

import sys


def sum_of_primes(limit):
    """Sum all primes up to limit using a Sieve of Eratosthenes."""
    if limit < 3:
        return 0
    sieve = bytearray([1]) * limit
    sieve[0] = 0
    sieve[1] = 0
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = bytearray(len(sieve[i*i::i]))
    return sum(i for i, v in enumerate(sieve) if v)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    result = sum_of_primes(n)
    print(result)
