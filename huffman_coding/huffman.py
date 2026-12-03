"""Huffman coding from scratch.

Builds an optimal prefix-free binary code from character frequencies,
encodes text to a bit string, decodes it back, and reports compression
statistics (compression ratio, average code length, entropy).
"""

import heapq
import math
from collections import Counter


class HuffmanNode:
    """A node in the Huffman tree (leaf nodes carry a character)."""

    def __init__(self, char=None, freq=0, left=None, right=None):
        self.char = char
        self.freq = freq
        self.left = left
        self.right = right

    @property
    def is_leaf(self):
        return self.left is None and self.right is None


def _validate_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string, got %s" % type(text).__name__)
    if not text:
        raise ValueError("text must not be empty")


def build_frequency_table(text):
    """Return a dict mapping each character in *text* to its count."""
    _validate_text(text)
    return dict(Counter(text))


def build_tree(freq_table):
    """Build a Huffman tree from a {char: count} frequency table.

    Returns the root HuffmanNode. Raises ValueError on an empty table.
    """
    if not isinstance(freq_table, dict):
        raise TypeError("freq_table must be a dict, got %s"
                        % type(freq_table).__name__)
    if not freq_table:
        raise ValueError("freq_table must not be empty")
    for char, count in freq_table.items():
        if not isinstance(char, str) or len(char) != 1:
            raise ValueError("frequency table keys must be single characters")
        if not isinstance(count, int) or count <= 0:
            raise ValueError("frequencies must be positive integers")

    heap = []
    counter = 0
    for char, freq in sorted(freq_table.items()):
        heapq.heappush(heap, (freq, counter, HuffmanNode(char, freq)))
        counter += 1
    while len(heap) > 1:
        freq1, _, node1 = heapq.heappop(heap)
        freq2, _, node2 = heapq.heappop(heap)
        merged = HuffmanNode(None, freq1 + freq2, node1, node2)
        heapq.heappush(heap, (freq1 + freq2, counter, merged))
        counter += 1
    return heap[0][2]


def build_codes(root):
    """Return a dict mapping each character to its Huffman bit string."""
    if not isinstance(root, HuffmanNode):
        raise TypeError("root must be a HuffmanNode")
    codes = {}

    def walk(node, prefix):
        if node.is_leaf:
            # A single unique character gets the code "0" (no empty code).
            codes[node.char] = prefix or "0"
            return
        walk(node.left, prefix + "0")
        walk(node.right, prefix + "1")

    walk(root, "")
    return codes


def encode(text, codes=None):
    """Encode *text* to a bit string.

    If *codes* is None a code table is built from the text itself.
    Returns (bitstring, codes).
    """
    _validate_text(text)
    if codes is None:
        codes = build_codes(build_tree(build_frequency_table(text)))
    missing = set(text) - set(codes)
    if missing:
        raise ValueError("no Huffman code for character(s): %s"
                         % sorted(missing))
    return "".join(codes[ch] for ch in text), codes


def decode(bitstring, root):
    """Decode a bit string back to text using the Huffman tree *root*."""
    if not isinstance(bitstring, str):
        raise TypeError("bitstring must be a string, got %s"
                        % type(bitstring).__name__)
    if any(ch not in "01" for ch in bitstring):
        raise ValueError("bitstring must contain only '0' and '1'")
    if not isinstance(root, HuffmanNode):
        raise TypeError("root must be a HuffmanNode")
    if root.is_leaf:
        # Every bit decodes to the single character.
        return root.char * len(bitstring)
    result = []
    node = root
    for bit in bitstring:
        node = node.left if bit == "0" else node.right
        if node is None:
            raise ValueError("bitstring does not match the Huffman tree")
        if node.is_leaf:
            result.append(node.char)
            node = root
    if node is not root:
        raise ValueError("bitstring ends mid-code (truncated input)")
    return "".join(result)


def entropy(freq_table):
    """Shannon entropy of the character distribution, in bits per symbol."""
    total = sum(freq_table.values())
    if total == 0:
        raise ValueError("freq_table must not be empty")
    return -sum((count / total) * math.log2(count / total)
                for count in freq_table.values())


def average_code_length(codes, freq_table):
    """Expected code length in bits per symbol for *codes*."""
    total = sum(freq_table.values())
    if total == 0:
        raise ValueError("freq_table must not be empty")
    return sum(len(codes[ch]) * count / total
               for ch, count in freq_table.items())


def compression_ratio(original_text, encoded_bits):
    """Encoded bits / original bits (8 bits per character). Lower is better."""
    _validate_text(original_text)
    if not isinstance(encoded_bits, str):
        raise TypeError("encoded_bits must be a string")
    return len(encoded_bits) / (8 * len(original_text))


def compress(text):
    """One-shot helper: returns a dict with tree, codes, bits and stats."""
    _validate_text(text)
    freq_table = build_frequency_table(text)
    root = build_tree(freq_table)
    codes = build_codes(root)
    bits, _ = encode(text, codes)
    return {
        "tree": root,
        "codes": codes,
        "bits": bits,
        "original_bits": 8 * len(text),
        "compressed_bits": len(bits),
        "compression_ratio": compression_ratio(text, bits),
        "average_code_length": average_code_length(codes, freq_table),
        "entropy": entropy(freq_table),
    }


__all__ = [
    "HuffmanNode",
    "average_code_length",
    "build_codes",
    "build_frequency_table",
    "build_tree",
    "compress",
    "compression_ratio",
    "decode",
    "encode",
    "entropy",
]
