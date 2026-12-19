"""Demo: RLE pairs, packed bytes, ratios for runny vs alternating data."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_length_encoder.run_length_encoder import (
    analyze,
    decode,
    decode_from_bytes,
    encode,
    encode_to_bytes,
)


def main():
    text = "aaabbbbbbccdaa"
    pairs = encode(text)
    print(f"{text!r} -> {pairs}")
    print(f"round-trip ok: {decode(pairs) == text}")

    data = b"\x00" * 300 + b"\xff" * 10 + b"abc"
    packed = encode_to_bytes(data)
    print(f"\n{len(data)} bytes (300 zeros, 10 0xff, 'abc') -> "
          f"{len(packed)} packed bytes {list(packed)}")
    print(f"packed round-trip ok: {decode_from_bytes(packed) == data} "
          f"(ratio {len(packed) / len(data):.3f})")

    runny = analyze("a" * 100 + "b" * 100)
    alternating = analyze("ab" * 100)
    print(f"\nrunny text:       ratio {runny['compression_ratio']:.3f} "
          f"({runny['run_count']} runs)")
    print(f"alternating text: ratio {alternating['compression_ratio']:.3f} "
          f"({alternating['run_count']} runs) -- RLE expands this")


if __name__ == "__main__":
    main()
