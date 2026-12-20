"""Demo: Huffman coding on English-like text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huffman_coder.huffman_coder import HuffmanCoder

TEXT = (b"the quick brown fox jumps over the lazy dog and then "
        b"the dog runs away while the fox watches the river ")


def main():
    data = TEXT * 200
    coder = HuffmanCoder().fit(data)
    packed, bit_length = coder.encode(data)
    print(f"original={len(data)}B packed={len(packed)}B "
          f"ratio={len(packed) / len(data):.3f}")
    print(f"entropy={coder.entropy():.3f} bits/symbol "
          f"avg_code_length={coder.average_code_length():.3f} bits/symbol")
    shortest = min(coder.codebook.items(), key=lambda kv: len(kv[1]))
    print(f"distinct symbols={len(coder.codebook)} shortest code: "
          f"{chr(shortest[0])!r} -> {shortest[1]}")
    print(f"round-trip ok: {coder.decode(packed, bit_length) == data}")


if __name__ == "__main__":
    main()
