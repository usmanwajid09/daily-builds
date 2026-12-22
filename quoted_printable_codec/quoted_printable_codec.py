"""RFC 2045 quoted-printable encoding/decoding, from scratch.

Quoted-printable keeps mostly-ASCII text readable in 7-bit mail:
printable ASCII (except ``=``) stays literal, everything else
becomes ``=XX`` hex.  Three rules do the real work:

* ``=`` itself is always escaped as ``=3D``.
* Space/tab may stay literal mid-line, but trailing whitespace is
  encoded (``=20`` / ``=09``) because transports may strip it.
* Lines are at most 76 characters; a longer logical line is split
  with a soft break -- a ``=`` at end of line, which the decoder
  removes, joining the pieces back together.

Existing line breaks (LF or CRLF) are preserved as-is; a lone CR is
data and is escaped as ``=0D``.  Soft breaks inserted by the encoder
use LF.  The decoder is strict: a bare ``=`` that is neither a soft
break nor two hex digits is an error.
"""

from __future__ import annotations

__all__ = ["MAX_LINE", "encode", "decode",
           "encode_quoted_printable", "decode_quoted_printable"]

MAX_LINE = 76
_HEX = "0123456789ABCDEF"
_HEX_VALUES = {ch: i for i, ch in enumerate(_HEX)}
_HEX_VALUES.update({ch.lower(): i for i, ch in enumerate(_HEX)})


def _token(byte, trailing):
    """One byte -> literal char or =XX escape.

    *trailing* marks space/tab at the end of a logical line, which
    must be encoded rather than left literal.
    """
    if byte in (0x20, 0x09) and not trailing:
        return chr(byte)
    if 33 <= byte <= 126 and byte != 0x3D:  # printable, not '='
        return chr(byte)
    return "=" + _HEX[byte >> 4] + _HEX[byte & 0x0F]


def _wrap(tokens):
    """Join tokens into lines of <= MAX_LINE chars with soft breaks.

    A line that is followed by more content must leave room for the
    soft-break ``=``, so its content is capped at MAX_LINE - 1.
    A literal space/tab is never left at the end of a wrapped line
    (it would be trailing whitespace); it moves to the next line.
    """
    lines = []
    current = []
    length = 0
    for index, token in enumerate(tokens):
        limit = MAX_LINE if index == len(tokens) - 1 else MAX_LINE - 1
        if length + len(token) > limit and current:
            moved = []
            while current and current[-1] in (" ", "\t"):
                moved.append(current.pop())
            lines.append("".join(current) + "=")
            current = list(reversed(moved))
            length = sum(len(t) for t in current)
        current.append(token)
        length += len(token)
    lines.append("".join(current))
    return "\n".join(lines)


def encode(data):
    """Encode *data* (bytes) to quoted-printable ``bytes``."""
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    out = []
    pos = 0
    while pos <= len(data):
        # Split off one logical line, keeping its terminator.
        end = data.find(b"\n", pos)
        if end == -1:
            line, terminator, pos = data[pos:], b"", len(data) + 1
        elif end > pos and data[end - 1:end] == b"\r":
            line, terminator, pos = data[pos:end - 1], b"\r\n", end + 1
        else:
            line, terminator, pos = data[pos:end], b"\n", end + 1
        # Trailing space/tab run must be encoded, byte by byte.
        trailing_from = len(line)
        while trailing_from > 0 and line[trailing_from - 1] in (0x20, 0x09):
            trailing_from -= 1
        tokens = [_token(byte, index >= trailing_from)
                  for index, byte in enumerate(line)]
        out.append(_wrap(tokens).encode("ascii") + terminator)
        if end == -1:
            break
    return b"".join(out)


def decode(data):
    """Decode quoted-printable ``bytes`` (or ASCII ``str``) to bytes.

    Soft breaks (``=`` + LF/CRLF) vanish, ``=XX`` becomes one byte,
    everything else passes through.  A bare ``=`` raises ValueError.
    """
    if isinstance(data, str):
        try:
            data = data.encode("ascii")
        except UnicodeEncodeError:
            raise ValueError("quoted-printable input must be ASCII") from None
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    out = bytearray()
    pos = 0
    while pos < len(data):
        byte = data[pos]
        if byte != 0x3D:  # not '='
            out.append(byte)
            pos += 1
            continue
        rest = data[pos + 1:pos + 3]
        if rest[:1] == b"\n":
            pos += 2  # soft break
        elif rest == b"\r\n":
            pos += 3  # soft break
        elif len(rest) == 2 and all(chr(c) in _HEX_VALUES for c in rest):
            out.append(_HEX_VALUES[chr(rest[0])] * 16
                       + _HEX_VALUES[chr(rest[1])])
            pos += 3
        else:
            raise ValueError(
                f"invalid quoted-printable escape at position {pos}: "
                f"'=' must be followed by two hex digits or a line break")
    return bytes(out)


encode_quoted_printable = encode
decode_quoted_printable = decode
