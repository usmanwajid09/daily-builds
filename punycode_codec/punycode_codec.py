"""RFC 3492 punycode (Bootstring) for a single DNS label, from scratch.

Punycode copies the ASCII ("basic") characters verbatim, appends a
``-`` delimiter, then encodes the non-ASCII characters as a sequence
of variable-length base-36 numbers describing, for each one, its
code point delta and insertion position.  A bias that adapts after
every character keeps those numbers short when code points cluster
(as they do within one script).  IDNA wraps the result with the
``xn--`` prefix so resolvers can tell it apart from a plain label.

``encode``/``decode`` handle the ``xn--`` label form (a pure-ASCII
label passes through unchanged, per IDNA); ``encode_raw`` /
``decode_raw`` are the bare RFC 3492 transform with no prefix and
no label restrictions.
"""

from __future__ import annotations

__all__ = ["encode", "decode", "encode_raw", "decode_raw",
           "encode_label", "decode_label"]

_BASE = 36
_TMIN = 1
_TMAX = 26
_SKEW = 38
_DAMP = 700
_INITIAL_BIAS = 72
_INITIAL_N = 128
_DELIMITER = "-"
_PREFIX = "xn--"
_MAX_LABEL = 63  # DNS label length limit, in characters


def _digit_value(ch):
    if "a" <= ch <= "z":
        return ord(ch) - ord("a")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A")
    if "0" <= ch <= "9":
        return ord(ch) - ord("0") + 26
    return None


def _digit_char(value):
    # 0..25 -> a..z, 26..35 -> 0..9
    return chr(ord("a") + value) if value < 26 else chr(ord("0") + value - 26)


def _adapt(delta, num_points, first_time):
    delta //= _DAMP if first_time else 2
    delta += delta // num_points
    k = 0
    while delta > ((_BASE - _TMIN) * _TMAX) // 2:
        delta //= _BASE - _TMIN
        k += _BASE
    return k + (_BASE - _TMIN + 1) * delta // (delta + _SKEW)


def _threshold(k, bias):
    if k <= bias:
        return _TMIN
    if k >= bias + _TMAX:
        return _TMAX
    return k - bias


def encode_raw(text):
    """Encode a Unicode string to bare punycode (no ``xn--`` prefix)."""
    if not isinstance(text, str):
        raise ValueError(f"text must be str, got {type(text).__name__}")
    for ch in text:
        if 0xD800 <= ord(ch) <= 0xDFFF:
            raise ValueError(f"cannot punycode-encode surrogate U+{ord(ch):04X}")
    out = [ch for ch in text if ord(ch) < 0x80]
    basic = handled = len(out)
    if basic:
        out.append(_DELIMITER)
    n = _INITIAL_N
    delta = 0
    bias = _INITIAL_BIAS
    while handled < len(text):
        m = min(ord(ch) for ch in text if ord(ch) >= n)
        delta += (m - n) * (handled + 1)
        if delta > 0x7FFFFFFF:
            raise ValueError("punycode overflow: input too large to encode")
        n = m
        for ch in text:
            cp = ord(ch)
            if cp < n:
                delta += 1
            elif cp == n:
                q = delta
                k = _BASE
                while True:
                    t = _threshold(k, bias)
                    if q < t:
                        break
                    out.append(_digit_char(t + (q - t) % (_BASE - t)))
                    q = (q - t) // (_BASE - t)
                    k += _BASE
                out.append(_digit_char(q))
                bias = _adapt(delta, handled + 1, handled == basic)
                delta = 0
                handled += 1
        delta += 1
        n += 1
    return "".join(out)


def decode_raw(text):
    """Decode bare punycode (no ``xn--`` prefix) to a Unicode string."""
    if isinstance(text, (bytes, bytearray, memoryview)):
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ValueError("punycode must be ASCII") from None
    if not isinstance(text, str):
        raise ValueError(f"text must be str or bytes, got {type(text).__name__}")
    if any(ord(ch) >= 0x80 for ch in text):
        raise ValueError("punycode must be ASCII")
    split = text.rfind(_DELIMITER)
    if split >= 0:
        output = list(text[:split])
        rest = text[split + 1:]
    else:
        output = []
        rest = text
    n = _INITIAL_N
    i = 0
    bias = _INITIAL_BIAS
    pos = 0
    while pos < len(rest):
        old_i = i
        weight = 1
        k = _BASE
        while True:
            if pos >= len(rest):
                raise ValueError("truncated punycode: incomplete digit sequence")
            digit = _digit_value(rest[pos])
            if digit is None:
                raise ValueError(
                    f"invalid punycode character {rest[pos]!r} at position {pos}")
            pos += 1
            i += digit * weight
            if i > 0x7FFFFFFF:
                raise ValueError("punycode overflow: value too large")
            t = _threshold(k, bias)
            if digit < t:
                break
            weight *= _BASE - t
            if weight > 0x7FFFFFFF:
                raise ValueError("punycode overflow: value too large")
            k += _BASE
        out_len = len(output) + 1
        bias = _adapt(i - old_i, out_len, old_i == 0)
        n += i // out_len
        i %= out_len
        if n > 0x10FFFF or 0xD800 <= n <= 0xDFFF:
            raise ValueError(f"punycode decodes to invalid code point U+{n:04X}")
        output.insert(i, chr(n))
        i += 1
    return "".join(output)


def encode(text):
    """Encode one DNS label: ``münchen`` -> ``xn--mnchen-3ya``.

    A pure-ASCII label is returned unchanged.  Raises ``ValueError``
    for an empty label, a label containing ``.`` or whitespace /
    control characters, or an encoded form over 63 characters.
    """
    if not isinstance(text, str):
        raise ValueError(f"label must be str, got {type(text).__name__}")
    if not text:
        raise ValueError("label must not be empty")
    if "." in text:
        raise ValueError("expected a single label, not a dotted domain name")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise ValueError("label must not contain whitespace or control characters")
    if text.isascii():
        if len(text) > _MAX_LABEL:
            raise ValueError(f"label exceeds {_MAX_LABEL} characters")
        return text
    encoded = _PREFIX + encode_raw(text)
    if len(encoded) > _MAX_LABEL:
        raise ValueError(
            f"encoded label is {len(encoded)} characters; limit is {_MAX_LABEL}")
    return encoded


def decode(text):
    """Decode one DNS label: ``xn--mnchen-3ya`` -> ``münchen``.

    A label without the ``xn--`` prefix is returned unchanged (it
    must be ASCII).  The prefix match is case-insensitive.
    """
    if isinstance(text, (bytes, bytearray, memoryview)):
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ValueError("encoded label must be ASCII") from None
    if not isinstance(text, str):
        raise ValueError(f"label must be str or bytes, got {type(text).__name__}")
    if not text:
        raise ValueError("label must not be empty")
    if "." in text:
        raise ValueError("expected a single label, not a dotted domain name")
    if text.lower().startswith(_PREFIX):
        if len(text) == len(_PREFIX):
            raise ValueError("xn-- prefix with no punycode payload")
        return decode_raw(text[len(_PREFIX):])
    if not text.isascii():
        raise ValueError("non-ASCII label without xn-- prefix is not encoded")
    return text


encode_label = encode
decode_label = decode
