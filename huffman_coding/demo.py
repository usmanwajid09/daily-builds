import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: Huffman coding on a sample paragraph."""

from huffman_coding.huffman import (
    average_code_length,
    build_codes,
    build_frequency_table,
    build_tree,
    compression_ratio,
    decode,
    encode,
    entropy,
)

SAMPLE = (
    "the quick brown fox jumps over the lazy dog. "
    "the quick brown fox jumps over the lazy dog. "
    "pack my box with five dozen liquor jugs."
)


def main():
    freq = build_frequency_table(SAMPLE)
    root = build_tree(freq)
    codes = build_codes(root)
    bits, _ = encode(SAMPLE, codes)
    decoded = decode(bits, root)

    original_bits = 8 * len(SAMPLE)
    ratio = compression_ratio(SAMPLE, bits)
    avg_len = average_code_length(codes, freq)
    ent = entropy(freq)

    print("Sample text (%d chars): %r" % (len(SAMPLE), SAMPLE))
    print("Distinct characters: %d" % len(freq))
    print("Huffman codes (top 8 by frequency):")
    for ch, count in sorted(freq.items(), key=lambda kv: -kv[1])[:8]:
        print("  %r (x%d) -> %s" % (ch, count, codes[ch]))
    print("Original size: %d bits (%d chars x 8)" % (original_bits, len(SAMPLE)))
    print("Compressed size: %d bits" % len(bits))
    print("Compression ratio: %.3f (saved %.1f%%)"
          % (ratio, 100 * (1 - ratio)))
    print("Average code length: %.3f bits/symbol" % avg_len)
    print("Entropy: %.3f bits/symbol" % ent)
    print("Round-trip exact: %s" % (decoded == SAMPLE))
    print("Compressed < original: %s" % (len(bits) < original_bits))
    print("Average code length >= entropy: %s" % (avg_len >= ent - 1e-9))


if __name__ == "__main__":
    main()
