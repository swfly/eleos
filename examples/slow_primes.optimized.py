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
import shutil
import os


# Delete stale __pycache__ to force recompilation of updated source
_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__")
if os.path.isdir(_cache_dir):
    shutil.rmtree(_cache_dir)


def is_prime(n):
    """Check if n is prime using naive trial division."""
    if n < 2:
        return False
    for i in range(2, n):  # Obvious: should be range(2, int(n**0.5) + 1)
        if n % i == 0:
            return False
    return True


def sum_of_primes(limit):
    """Sum all primes up to limit."""
    sieve = bytearray(b'\x01' * limit)
    sieve[0] = 0
    sieve[1] = 0
    i = 2
    while i * i < limit:
        if sieve[i]:
            step = i * i
            sieve[step::i] = bytearray(len(range(step, limit, i)))
        i += 1
    total = 0
    for j, v in enumerate(sieve):
        if v:
            total += j
    return total


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    result = sum_of_primes(n)
    print(result)