"""Demo: Golomb/Rice round-trips and compression vs fixed width."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from golomb_coding.golomb_coding import (
    decode,
    decode_bytes,
    decode_rice,
    encode,
    encode_rice,
    encode_to_bytes,
    encode_value,
    suggest_m,
)


def main():
    print(f"encode_value(42, m=10) = {encode_value(42, 10)}")
    print(f"encode_value(5,  m=4)  = {encode_value(5, 4)}  (Rice k=2)")

    rng = random.Random(42)
    # Geometric-ish data: mostly small, occasionally large.
    values = [int(rng.expovariate(1 / 20)) for _ in range(1000)]
    mean = sum(values) / len(values)
    m = suggest_m(mean)
    bits = encode(values, m)
    packed = encode_to_bytes(values, m)
    print(f"\n1000 geometric values, mean={mean:.1f}, suggested m={m}")
    print(f"Golomb: {len(bits)} bits ({len(packed)} bytes), "
          f"round-trip ok: {decode(bits, m) == values}, "
          f"bytes ok: {decode_bytes(packed, m, len(values)) == values}")
    print(f"fixed 8-bit width would need {len(values) * 8} bits")

    rice_bits = encode_rice(values, 4)
    print(f"Rice k=4: {len(rice_bits)} bits, "
          f"round-trip ok: {decode_rice(rice_bits, 4) == values}")


if __name__ == "__main__":
    main()
