"""Huffman coding for bytes.

Builds an optimal prefix code from symbol frequencies: frequent
bytes get short codes, rare bytes get long ones, and no code is a
prefix of another so the bitstream decodes unambiguously.  The
average code length is within one bit of the source entropy.

:class:`HuffmanCoder` is fitted on training data (or explicit
frequencies); ``encode`` packs bits into bytes and ``decode``
reverses it given the exact bit length.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections import Counter

__all__ = ["HuffmanCoder", "build_codebook", "entropy"]


def _validate_frequencies(frequencies):
    if not hasattr(frequencies, "items"):
        raise ValueError("frequencies must be a mapping of symbol -> count")
    freq = {}
    for symbol, count in frequencies.items():
        if isinstance(symbol, bool) or not isinstance(symbol, int) \
                or not 0 <= symbol <= 255:
            raise ValueError(f"symbol must be an int in 0..255, got {symbol!r}")
        if isinstance(count, bool) or not isinstance(count, (int, float)) \
                or not math.isfinite(count) or count <= 0:
            raise ValueError(f"count for {symbol} must be positive, got {count!r}")
        freq[symbol] = count
    if not freq:
        raise ValueError("frequencies must not be empty")
    return freq


def build_codebook(frequencies):
    """Return ``{symbol: bitstring}`` optimal prefix codes for *frequencies*.

    Ties are broken deterministically (leaves before merged nodes,
    then insertion order) so the same frequencies always give the
    same codebook.
    """
    freq = _validate_frequencies(frequencies)
    if len(freq) == 1:
        return {next(iter(freq)): "0"}
    counter = itertools.count()
    # Heap entries: (weight, tiebreak, node); node is symbol or (left, right).
    heap = [(count, next(counter), symbol) for symbol, count in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        w1, _, left = heapq.heappop(heap)
        w2, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, next(counter), (left, right)))
    codes = {}

    def walk(node, prefix):
        if isinstance(node, int):
            codes[node] = prefix
        else:
            walk(node[0], prefix + "0")
            walk(node[1], prefix + "1")

    walk(heap[0][2], "")
    return codes


def entropy(frequencies):
    """Shannon entropy (bits/symbol) of a frequency mapping."""
    freq = _validate_frequencies(frequencies)
    total = sum(freq.values())
    return -sum((c / total) * math.log2(c / total) for c in freq.values())


class HuffmanCoder:
    """Huffman encoder/decoder fitted on data or frequencies."""

    def __init__(self, frequencies=None):
        self.codebook = {}
        self.frequencies = {}
        if frequencies is not None:
            self.fit_frequencies(frequencies)

    def fit(self, data):
        """Fit on *data* (bytes) and return self."""
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        if not isinstance(data, bytes):
            raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
        if not data:
            raise ValueError("cannot fit Huffman coder on empty data")
        return self.fit_frequencies(Counter(data))

    def fit_frequencies(self, frequencies):
        self.frequencies = _validate_frequencies(frequencies)
        self.codebook = build_codebook(self.frequencies)
        self._reverse = {code: symbol for symbol, code in self.codebook.items()}
        self._max_len = max(len(c) for c in self.codebook.values())
        return self

    def _check_fitted(self):
        if not self.codebook:
            raise ValueError("coder is not fitted; call fit() first")

    def encode_bits(self, data):
        """Encode *data* to a ``'0'``/``'1'`` string."""
        self._check_fitted()
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        if not isinstance(data, bytes):
            raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
        try:
            return "".join(self.codebook[b] for b in data)
        except KeyError as exc:
            raise ValueError(
                f"symbol {exc.args[0]} not in codebook; refit on data "
                "containing it") from None

    def encode(self, data):
        """Encode *data* to ``(packed_bytes, bit_length)``."""
        bits = self.encode_bits(data)
        padded = bits + "0" * (-len(bits) % 8)
        packed = int(padded, 2).to_bytes(len(padded) // 8, "big") if padded else b""
        return packed, len(bits)

    def decode_bits(self, bits):
        """Decode a ``'0'``/``'1'`` string back to bytes."""
        self._check_fitted()
        if not isinstance(bits, str) or set(bits) - {"0", "1"}:
            raise ValueError("bits must be a string of '0' and '1'")
        out = bytearray()
        current = ""
        for bit in bits:
            current += bit
            symbol = self._reverse.get(current)
            if symbol is not None:
                out.append(symbol)
                current = ""
            elif len(current) > self._max_len:
                raise ValueError("invalid bit sequence: no code matches")
        if current:
            raise ValueError("truncated bit sequence: ends mid-code")
        return bytes(out)

    def decode(self, packed, bit_length):
        """Decode ``(packed_bytes, bit_length)`` from :meth:`encode`."""
        self._check_fitted()
        if isinstance(packed, (bytearray, memoryview)):
            packed = bytes(packed)
        if not isinstance(packed, bytes):
            raise ValueError("packed must be bytes-like")
        if isinstance(bit_length, bool) or not isinstance(bit_length, int) \
                or bit_length < 0:
            raise ValueError("bit_length must be a non-negative int")
        if bit_length > 8 * len(packed):
            raise ValueError("bit_length exceeds packed data size")
        bits = "".join(format(b, "08b") for b in packed)[:bit_length]
        return self.decode_bits(bits)

    def average_code_length(self):
        """Expected bits/symbol under the fitted frequencies."""
        self._check_fitted()
        total = sum(self.frequencies.values())
        return sum(self.frequencies[s] * len(self.codebook[s])
                   for s in self.codebook) / total

    def entropy(self):
        """Entropy (bits/symbol) of the fitted frequencies."""
        self._check_fitted()
        return entropy(self.frequencies)
