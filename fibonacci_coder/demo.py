"""Demo: Fibonacci codewords and sequence compression."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fibonacci_coder.fibonacci_coder import (
    analyze, decode_sequence, encode, zeckendorf,
)

def main():
    print("codewords: " + ", ".join(f"{n}->{encode(n)}" for n in range(1, 11)))
    print(f"zeckendorf(100) = {zeckendorf(100)} (sum {sum(zeckendorf(100))})")
    gaps = [1, 1, 2, 1, 3, 1, 1, 4, 2, 1, 7, 1, 2, 1, 1, 5]
    result = analyze(gaps)
    print(f"posting gaps {gaps}")
    print(f"bits used {result['bits_used']} vs naive {result['naive_bits']} "
          f"(32/value), ratio {result['compression_ratio']:.3f}, "
          f"avg {result['avg_bits_per_value']:.2f} bits/value")
    print(f"round-trip ok: {decode_sequence(result['bits']) == gaps}")

if __name__ == "__main__":
    main()
