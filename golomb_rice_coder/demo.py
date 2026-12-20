"""Demo: Rice coding of geometric gaps vs fixed 8-bit storage."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from golomb_rice_coder.golomb_rice_coder import (average_bits, decode_values,
                                                 encode_values, optimal_k,
                                                 optimal_m)


def main():
    rng = random.Random(3)
    # Geometric gaps (mean ~7), like inter-arrival times / residuals.
    gaps = []
    while len(gaps) < 10_000:
        gap = 0
        while rng.random() < 0.875:
            gap += 1
        gaps.append(gap)
    k = optimal_k(gaps)
    packed, used_k = encode_values(gaps, k=k)
    print(f"values={len(gaps)} mean={sum(gaps) / len(gaps):.2f} max={max(gaps)}")
    print(f"optimal Rice k={used_k}: {len(packed)}B "
          f"({average_bits(gaps, k=k):.2f} bits/value vs 8 fixed)")
    m = optimal_m(gaps)
    print(f"optimal Golomb m={m}: {average_bits(gaps, m=m):.2f} bits/value")
    print(f"round-trip ok: {decode_values(packed, len(gaps), k=k) == gaps}")


if __name__ == "__main__":
    main()
