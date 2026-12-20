"""Arithmetic coding for bytes (integer range coder).

Arithmetic coding represents a whole message as a sub-interval of
[0, 1): each symbol narrows the interval in proportion to its
probability, and the output is a binary fraction inside the final
interval.  Unlike Huffman coding it is not limited to whole bits
per symbol, so it approaches the source entropy closely even for
very skewed distributions (e.g. 99% one symbol costs ~0.08
bits/symbol, where Huffman still spends a full bit).

This is the classic Witten-Neal-Cleary integer implementation with
a 32-bit range, E1/E2/E3 renormalisation and a pending-bits counter.
An explicit EOF symbol (256) terminates the stream, so the decoder
needs no separate length.  Frequencies are scaled so their total is
at most ``MAX_TOTAL`` while keeping every symbol's count >= 1.
"""

from __future__ import annotations

import math
from collections import Counter

__all__ = ["ArithmeticCoder", "EOF_SYMBOL", "MAX_TOTAL"]

EOF_SYMBOL = 256
MAX_TOTAL = 1 << 14

_TOP = 1 << 32
_HALF = _TOP >> 1
_QUARTER = _TOP >> 2
_THREE_QUARTER = 3 * _QUARTER
_MASK = _TOP - 1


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


def _scale(freq):
    """Scale counts (plus EOF=1) so the total is <= MAX_TOTAL, min 1 each."""
    total = sum(freq.values())
    scaled = {}
    for symbol, count in freq.items():
        scaled[symbol] = max(1, int(count * (MAX_TOTAL - 1) / total)) \
            if total > MAX_TOTAL - 1 else max(1, int(round(count)))
    scaled[EOF_SYMBOL] = 1
    # Rounding can push the total over the cap; trim the largest counts.
    while sum(scaled.values()) > MAX_TOTAL:
        biggest = max((s for s in scaled if s != EOF_SYMBOL),
                      key=lambda s: scaled[s])
        if scaled[biggest] <= 1:
            break
        scaled[biggest] -= 1
    return scaled


class _BitWriter:
    def __init__(self):
        self.bits = []

    def write(self, bit, pending):
        self.bits.append(bit)
        self.bits.extend([1 - bit] * pending)

    def to_bytes(self):
        bits = "".join(str(b) for b in self.bits)
        bits += "0" * (-len(bits) % 8)
        return int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""


class _BitReader:
    def __init__(self, data):
        self._bits = "".join(format(b, "08b") for b in data)
        self._pos = 0

    def read(self):
        if self._pos >= len(self._bits):
            return 0  # implicit zero padding past the end
        bit = int(self._bits[self._pos])
        self._pos += 1
        return bit


class ArithmeticCoder:
    """Arithmetic encoder/decoder fitted on data or frequencies."""

    def __init__(self, frequencies=None):
        self.frequencies = {}
        self._cum = {}
        self._total = 0
        if frequencies is not None:
            self.fit_frequencies(frequencies)

    def fit(self, data):
        """Fit on *data* (bytes) and return self."""
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        if not isinstance(data, bytes):
            raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
        if not data:
            raise ValueError("cannot fit arithmetic coder on empty data")
        return self.fit_frequencies(Counter(data))

    def fit_frequencies(self, frequencies):
        self.frequencies = _validate_frequencies(frequencies)
        scaled = _scale(self.frequencies)
        self._symbols = sorted(scaled)
        self._cum = {}
        running = 0
        for symbol in self._symbols:
            self._cum[symbol] = (running, running + scaled[symbol])
            running += scaled[symbol]
        self._total = running
        return self

    def _check_fitted(self):
        if not self._cum:
            raise ValueError("coder is not fitted; call fit() first")

    def encode(self, data):
        """Encode *data* (bytes) to packed bytes (EOF-terminated)."""
        self._check_fitted()
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        if not isinstance(data, bytes):
            raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
        unknown = [b for b in set(data) if b not in self._cum]
        if unknown:
            raise ValueError(
                f"symbol {unknown[0]} not in model; refit on data containing it")
        writer = _BitWriter()
        low, high, pending = 0, _MASK, 0
        for symbol in list(data) + [EOF_SYMBOL]:
            cum_low, cum_high = self._cum[symbol]
            span = high - low + 1
            high = low + span * cum_high // self._total - 1
            low = low + span * cum_low // self._total
            while True:
                if high < _HALF:
                    writer.write(0, pending)
                    pending = 0
                elif low >= _HALF:
                    writer.write(1, pending)
                    pending = 0
                    low -= _HALF
                    high -= _HALF
                elif low >= _QUARTER and high < _THREE_QUARTER:
                    pending += 1
                    low -= _QUARTER
                    high -= _QUARTER
                else:
                    break
                low = (low << 1) & _MASK
                high = ((high << 1) | 1) & _MASK
        pending += 1
        writer.write(0 if low < _QUARTER else 1, pending)
        return writer.to_bytes()

    def decode(self, packed, max_symbols=10_000_000):
        """Decode packed bytes from :meth:`encode` back to bytes.

        ``max_symbols`` guards against corrupt streams that never
        emit EOF.
        """
        self._check_fitted()
        if isinstance(packed, (bytearray, memoryview)):
            packed = bytes(packed)
        if not isinstance(packed, bytes):
            raise ValueError("packed must be bytes-like")
        if not packed:
            raise ValueError("packed data must not be empty")
        if isinstance(max_symbols, bool) or not isinstance(max_symbols, int) \
                or max_symbols <= 0:
            raise ValueError("max_symbols must be a positive int")
        reader = _BitReader(packed)
        value = 0
        for _ in range(32):
            value = ((value << 1) | reader.read()) & _MASK
        low, high = 0, _MASK
        out = bytearray()
        while True:
            span = high - low + 1
            scaled = ((value - low + 1) * self._total - 1) // span
            symbol = next(s for s in self._symbols
                          if self._cum[s][0] <= scaled < self._cum[s][1])
            if symbol == EOF_SYMBOL:
                return bytes(out)
            out.append(symbol)
            if len(out) > max_symbols:
                raise ValueError(
                    "decoded stream exceeds max_symbols; data may be corrupt")
            cum_low, cum_high = self._cum[symbol]
            high = low + span * cum_high // self._total - 1
            low = low + span * cum_low // self._total
            while True:
                if high < _HALF:
                    pass
                elif low >= _HALF:
                    low -= _HALF
                    high -= _HALF
                    value -= _HALF
                elif low >= _QUARTER and high < _THREE_QUARTER:
                    low -= _QUARTER
                    high -= _QUARTER
                    value -= _QUARTER
                else:
                    break
                low = (low << 1) & _MASK
                high = ((high << 1) | 1) & _MASK
                value = ((value << 1) | reader.read()) & _MASK

    def entropy(self):
        """Entropy (bits/symbol) of the fitted frequencies."""
        self._check_fitted()
        total = sum(self.frequencies.values())
        return -sum((c / total) * math.log2(c / total)
                    for c in self.frequencies.values())
