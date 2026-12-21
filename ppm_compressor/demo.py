"""Demo: PPM round-trips and bits/byte vs the order-0 baseline."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ppm_compressor.ppm_compressor import compress, decompress, evaluate


def main():
    rng = random.Random(7)
    samples = {
        "text": b"the quick brown fox jumps over the lazy dog. " * 30,
        "repetitive": b"abcabcabcabc" * 100,
        "random": bytes(rng.randrange(256) for _ in range(2000)),
        "empty": b"",
    }
    for name, data in samples.items():
        packed = compress(data, order=3)
        ok = decompress(packed) == data
        if data:
            stats = evaluate(data, order=3)
            print(f"{name}: {len(data)} -> {len(packed)} bytes, "
                  f"PPM {stats['ppm_bits_per_byte']:.3f} bits/byte vs "
                  f"order-0 {stats['order0_bits_per_byte']:.3f}, "
                  f"round-trip ok: {ok}")
        else:
            print(f"{name}: {len(data)} -> {len(packed)} bytes "
                  f"(header only), round-trip ok: {ok}")
    for order in (0, 1, 2, 3, 5):
        stats = evaluate(samples["text"], order=order)
        print(f"order {order}: {stats['compressed_bytes']} bytes, "
              f"{stats['ppm_bits_per_byte']:.3f} bits/byte")


if __name__ == "__main__":
    main()
