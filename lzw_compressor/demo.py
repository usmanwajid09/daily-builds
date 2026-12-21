"""Demo: LZW round-trips and ratios on text, runs and random bytes."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lzw_compressor.lzw_compressor import (
    compression_ratio, compress, decompress, lzw_encode)


def main():
    rng = random.Random(7)
    samples = {
        "text": b"the quick brown fox jumps over the lazy dog. " * 20,
        "repetitive": b"abcabcabcabc" * 100,
        "run": b"A" * 5000,
        "random": bytes(rng.randrange(256) for _ in range(2000)),
        "empty": b"",
    }
    for name, data in samples.items():
        packed = compress(data)
        ok = decompress(packed) == data
        ratio = compression_ratio(data, packed) if data else 0.0
        print(f"{name}: {len(data)} -> {len(packed)} bytes "
              f"({len(lzw_encode(data))} codes), ratio {ratio:.3f}, "
              f"round-trip ok: {ok}")
    print("codes for b'ABABABAB':", lzw_encode(b"ABABABAB"))


if __name__ == "__main__":
    main()
