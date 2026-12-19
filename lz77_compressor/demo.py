"""Demo: LZ77 tokens, round-trip, and compression ratio."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lz77_compressor.lz77_compressor import analyze, compress, decompress


def main():
    data = b"abababababab"
    tokens = compress(data)
    print(f"data = {data!r}")
    print(f"tokens (offset, length, next) = {tokens}")
    print(f"round-trip ok: {decompress(tokens) == data}")

    text = b"the quick brown fox jumps over the lazy dog. " * 4
    result = analyze(text)
    print(f"\n{text[:45].decode()!r} x4")
    print(f"original {result['original_size']} bytes -> "
          f"{result['token_count']} tokens, estimated "
          f"{result['estimated_size']} bytes "
          f"(ratio {result['compression_ratio']:.2f})")
    print(f"round-trip ok: {result['round_trip_ok']}")

    run = analyze(b"a" * 100)
    print(f"\n100 x 'a' -> {run['token_count']} tokens, estimated "
          f"{run['estimated_size']} bytes (ratio {run['compression_ratio']:.2f}), "
          f"round-trip ok: {run['round_trip_ok']}")


if __name__ == "__main__":
    main()
