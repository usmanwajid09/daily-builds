"""Demo: LZ78 on repetitive log-like text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lz78_compressor.lz78_compressor import (compress, compression_stats,
                                             decompress, encode_tokens)


def main():
    line = b"2026-12-20 INFO worker processed job ok in 12ms\n"
    data = line * 400
    packed = compress(data)
    stats = compression_stats(data)
    print(f"original={stats['original_bytes']}B compressed="
          f"{stats['compressed_bytes']}B ratio={stats['ratio']:.3f} "
          f"bits/byte={stats['bits_per_byte']:.2f}")
    print(f"tokens={stats['tokens']} dictionary_phrases="
          f"{stats['dictionary_phrases']}")
    print(f"first tokens: {encode_tokens(b'abababab')}")
    print(f"round-trip ok: {decompress(packed) == data}")


if __name__ == "__main__":
    main()
