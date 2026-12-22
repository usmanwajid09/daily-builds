"""Quoted-printable codec (RFC 2045)."""

from .quoted_printable_codec import (
    MAX_LINE,
    decode,
    decode_quoted_printable,
    encode,
    encode_quoted_printable,
)

__all__ = ["MAX_LINE", "encode", "decode",
           "encode_quoted_printable", "decode_quoted_printable"]
