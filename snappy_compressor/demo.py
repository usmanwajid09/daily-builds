"""Demo: Snappy round-trips and ratios on text, runs and random bytes."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snappy_compressor.snappy_compressor import (
    compression_ratio, compress, decompress)


def main():
    rng = random.Random(7)
    samples = {
        "text": b"the quick brown fox jumps over the lazy dog. " * 20,
        "repetitive": b"abcabcabcabc" * 100,
        "run": b"A" * 5000,
        "log-like": b"".join(b"2026-12-21 INFO request ok id=%d\n" % i
                             for i in range(200)),
        "random": bytes(rng.randrange(256) for _ in range(2000)),
        "empty": b"",
    }
    for name, data in samples.items():
        packed = compress(data)
        ok = decompress(packed) == data
        ratio = compression_ratio(data, packed) if data else 0.0
        print(f"{name}: {len(data)} -> {len(packed)} bytes, "
              f"ratio {ratio:.3f}, round-trip ok: {ok}")


if __name__ == "__main__":
    main()
