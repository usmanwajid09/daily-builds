"""Prediction by Partial Matching (PPM) compression for bytes.

PPM predicts each byte from the longest available context: counts of
bytes that followed the previous ``order`` bytes, falling back
(escaping) to shorter contexts when the byte was never seen there,
and finally to a uniform order -1 model.  Escape probability uses
PPM method A: in a context with total count T over D distinct bytes,
P(escape) = D / (T + D) and P(byte) = count / (T + D).  Bytes seen
in a higher context are excluded from lower ones, since the decoder
already knows the byte is not one of them.

The resulting probabilities drive a 32-bit Witten-Neal-Cleary
arithmetic coder, so the output really is close to the predicted
bits/byte.  The model is adaptive and mirrored exactly by the
decoder, so nothing but a small header (magic, order, length) needs
storing.  Standard library only.
"""

from __future__ import annotations

import math

MAGIC = b"PPM1"
ESCAPE = 256
_MAX_COUNT_TOTAL = 2048
_TOP = 1 << 32
_HALF = _TOP >> 1
_QUARTER = _TOP >> 2
_MASK = _TOP - 1


def _check_bytes(data, name="data"):
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    if not isinstance(data, bytes):
        raise TypeError(f"{name} must be bytes, got {type(data).__name__}")
    return data


def _check_order(order):
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("order must be an int")
    if not 0 <= order <= 8:
        raise ValueError(f"order must be in [0, 8], got {order}")
    return order


class _RangeEncoder:
    def __init__(self):
        self.low = 0
        self.high = _MASK
        self.pending = 0
        self.bits = []

    def _emit(self, bit):
        self.bits.append(bit)
        self.bits.extend([1 - bit] * self.pending)
        self.pending = 0

    def encode(self, cum_low, cum_high, total):
        span = self.high - self.low + 1
        self.high = self.low + span * cum_high // total - 1
        self.low = self.low + span * cum_low // total
        while True:
            if self.high < _HALF:
                self._emit(0)
            elif self.low >= _HALF:
                self._emit(1)
                self.low -= _HALF
                self.high -= _HALF
            elif self.low >= _QUARTER and self.high < 3 * _QUARTER:
                self.pending += 1
                self.low -= _QUARTER
                self.high -= _QUARTER
            else:
                break
            self.low = (self.low << 1) & _MASK
            self.high = ((self.high << 1) | 1) & _MASK

    def finish(self):
        self.pending += 1
        self._emit(0 if self.low < _QUARTER else 1)
        out = bytearray()
        for i in range(0, len(self.bits), 8):
            chunk = self.bits[i:i + 8]
            byte = 0
            for bit in chunk:
                byte = (byte << 1) | bit
            out.append(byte << (8 - len(chunk)))
        return bytes(out)


class _RangeDecoder:
    def __init__(self, data):
        self.data = data
        self.bit_pos = 0
        self.low = 0
        self.high = _MASK
        self.code = 0
        for _ in range(32):
            self.code = (self.code << 1) | self._next_bit()

    def _next_bit(self):
        if self.bit_pos >= len(self.data) * 8:
            return 0
        byte = self.data[self.bit_pos // 8]
        bit = (byte >> (7 - self.bit_pos % 8)) & 1
        self.bit_pos += 1
        return bit

    def decode(self, cumulative, total):
        """Return the symbol index whose cumulative range holds the code."""
        span = self.high - self.low + 1
        value = ((self.code - self.low + 1) * total - 1) // span
        index = 0
        while cumulative[index + 1] <= value:
            index += 1
        cum_low, cum_high = cumulative[index], cumulative[index + 1]
        self.high = self.low + span * cum_high // total - 1
        self.low = self.low + span * cum_low // total
        while True:
            if self.high < _HALF:
                pass
            elif self.low >= _HALF:
                self.low -= _HALF
                self.high -= _HALF
                self.code -= _HALF
            elif self.low >= _QUARTER and self.high < 3 * _QUARTER:
                self.low -= _QUARTER
                self.high -= _QUARTER
                self.code -= _QUARTER
            else:
                break
            self.low = (self.low << 1) & _MASK
            self.high = ((self.high << 1) | 1) & _MASK
            self.code = ((self.code << 1) & _MASK) | self._next_bit()
        return index


class _PPMModel:
    """Adaptive order-k counts with escape and exclusion."""

    def __init__(self, order):
        self.order = order
        # contexts[order] maps context tuple -> {byte: count}
        self.contexts = [dict() for _ in range(order + 1)]
        self.history = [-1] * order  # -1 = start-of-data sentinel

    def _context(self, order):
        if order == 0:
            return ()
        return tuple(self.history[-order:])

    def _distribution(self, order, excluded):
        """(symbols, frequencies) for one level, escape last."""
        counts = self.contexts[order].get(self._context(order), {})
        symbols = []
        frequencies = []
        distinct = 0
        for symbol in sorted(counts):
            distinct += 1
            if symbol not in excluded:
                symbols.append(symbol)
                frequencies.append(counts[symbol])
        symbols.append(ESCAPE)
        frequencies.append(max(distinct, 1))
        return symbols, frequencies

    def events(self, symbol):
        """Yield (symbols, frequencies, chosen_index) down the fallback.

        Used by the encoder; the decoder walks the same levels.
        """
        excluded = set()
        for order in range(self.order, -1, -1):
            symbols, frequencies = self._distribution(order, excluded)
            if symbol in symbols:
                yield symbols, frequencies, symbols.index(symbol)
                return
            yield symbols, frequencies, len(symbols) - 1  # escape
            excluded.update(s for s in symbols if s != ESCAPE)
        remaining = [s for s in range(256) if s not in excluded]
        yield remaining, [1] * len(remaining), remaining.index(symbol)

    def update(self, symbol):
        for order in range(self.order + 1):
            context = self._context(order)
            counts = self.contexts[order].setdefault(context, {})
            counts[symbol] = counts.get(symbol, 0) + 1
            if sum(counts.values()) > _MAX_COUNT_TOTAL:
                for key in list(counts):
                    counts[key] = (counts[key] + 1) // 2
        self.history.append(symbol)
        if self.order:
            self.history = self.history[-self.order:]


def compress(data, order=3):
    """Compress bytes with adaptive PPM of the given order."""
    data = _check_bytes(data)
    order = _check_order(order)
    header = MAGIC + bytes([order]) + len(data).to_bytes(4, "big")
    if not data:
        return header
    model = _PPMModel(order)
    encoder = _RangeEncoder()
    for symbol in data:
        for _symbols, frequencies, index in model.events(symbol):
            cumulative = [0]
            for freq in frequencies:
                cumulative.append(cumulative[-1] + freq)
            encoder.encode(cumulative[index], cumulative[index + 1],
                           cumulative[-1])
        model.update(symbol)
    return header + encoder.finish()


def decompress(data):
    """Decompress bytes produced by :func:`compress`."""
    data = _check_bytes(data)
    header_size = len(MAGIC) + 1 + 4
    if len(data) < header_size:
        raise ValueError(
            f"compressed data too short: need {header_size}-byte header, "
            f"got {len(data)} bytes")
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError("bad magic: not a PPM1 stream")
    order = _check_order(data[len(MAGIC)])
    length = int.from_bytes(data[len(MAGIC) + 1:header_size], "big")
    payload = data[header_size:]
    if length == 0:
        return b""
    if not payload:
        raise ValueError("truncated PPM stream: missing coded payload")
    model = _PPMModel(order)
    decoder = _RangeDecoder(payload)
    out = bytearray()
    for _ in range(length):
        excluded = set()
        symbol = None
        for level in range(order, -2, -1):
            if level >= 0:
                symbols, frequencies = model._distribution(level, excluded)
            else:
                symbols = [s for s in range(256) if s not in excluded]
                frequencies = [1] * len(symbols)
            cumulative = [0]
            for freq in frequencies:
                cumulative.append(cumulative[-1] + freq)
            chosen = symbols[decoder.decode(cumulative, cumulative[-1])]
            if chosen != ESCAPE:
                symbol = chosen
                break
            excluded.update(s for s in symbols if s != ESCAPE)
        out.append(symbol)
        model.update(symbol)
    return bytes(out)


def estimate_bits(data, order=3):
    """Ideal coded bits for data under adaptive PPM (sum of -log2 p)."""
    data = _check_bytes(data)
    order = _check_order(order)
    model = _PPMModel(order)
    bits = 0.0
    for symbol in data:
        for _symbols, frequencies, index in model.events(symbol):
            bits += -math.log2(frequencies[index] / sum(frequencies))
        model.update(symbol)
    return bits


def order0_bits(data):
    """Static order-0 entropy of the data, in bits (the baseline)."""
    data = _check_bytes(data)
    if not data:
        raise ValueError("data must be non-empty")
    counts = {}
    for symbol in data:
        counts[symbol] = counts.get(symbol, 0) + 1
    n = len(data)
    return -sum(c * math.log2(c / n) for c in counts.values())


def evaluate(data, order=3):
    """Compare PPM against the order-0 baseline on the same data."""
    data = _check_bytes(data)
    if not data:
        raise ValueError("data must be non-empty")
    order = _check_order(order)
    compressed = compress(data, order=order)
    baseline = order0_bits(data)
    return {
        "bytes": len(data),
        "order": order,
        "compressed_bytes": len(compressed),
        "ppm_bits_per_byte": estimate_bits(data, order) / len(data),
        "order0_bits_per_byte": baseline / len(data),
        "order0_bits": baseline,
    }
