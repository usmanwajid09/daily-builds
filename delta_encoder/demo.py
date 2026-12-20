"""Demo: delta/zigzag/varint steps and sequence compression ratio."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from delta_encoder.delta_encoder import (
    analyze,
    decode_sequence,
    delta_encode,
    encode_sequence,
    varint_encode,
    zigzag_encode,
)


def main():
    timestamps = [1_700_000_000 + 60 * i + (i % 3) for i in range(20)]
    print(f"timestamps: {timestamps[:5]} ... ({len(timestamps)} values)")
    print(f"deltas:     {delta_encode(timestamps)}")
    result = analyze(timestamps)
    print(f"encoded {result['encoded_size']} bytes vs naive "
          f"{result['naive_size']} bytes (8/int), "
          f"ratio {result['compression_ratio']:.3f}")
    print(f"round-trip ok: {result['round_trip_ok']}")

    print("\nzigzag: " + ", ".join(
        f"{v}->{zigzag_encode(v)}" for v in (0, -1, 1, -2, 2, -63, 64)))
    print("varint: " + ", ".join(
        f"{v}->{varint_encode(v).hex()}" for v in (0, 127, 128, 300, 16384)))

    readings = [21, 22, 21, 23, 22, 22, 24, 23, 21, 20]
    encoded = encode_sequence(readings)
    print(f"\nreadings {readings} -> {len(encoded)} bytes {encoded.hex()}, "
          f"round-trip ok: {decode_sequence(encoded) == readings}")


if __name__ == "__main__":
    main()
