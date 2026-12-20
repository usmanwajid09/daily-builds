"""Demo: MTF indices for repetitive vs. varied data."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from move_to_front_transform.move_to_front_transform import (
    analyze, decode_text, encode_text, mtf_decode, mtf_encode,
)

def main():
    indices, alphabet = encode_text("banana")
    print(f"'banana' alphabet={alphabet!r} indices={indices} "
          f"round-trip ok: {decode_text(indices, alphabet) == 'banana'}")
    repetitive = b"a" * 30 + b"b" * 30 + b"c" * 30
    result = analyze(repetitive)
    print(f"repetitive {len(repetitive)} bytes: mean index "
          f"{result['mean_index']:.2f}, zero fraction "
          f"{result['zero_fraction']:.2f}, entropy "
          f"{result['entropy_bits']:.2f} bits/symbol, "
          f"round-trip ok: {result['round_trip_ok']}")
    varied = bytes(range(256))
    result = analyze(varied)
    print(f"all 256 byte values: mean index {result['mean_index']:.2f}, "
          f"entropy {result['entropy_bits']:.2f} bits/symbol, "
          f"round-trip ok: {mtf_decode(mtf_encode(varied)) == varied}")

if __name__ == "__main__":
    main()
