"""LEB128 varint codec (unsigned + zigzag signed)."""

from .varint_codec import (
    decode_list,
    decode_signed,
    decode_unsigned,
    encode_list,
    encode_signed,
    encode_unsigned,
    encoded_length,
    zigzag_decode,
    zigzag_encode,
)

__all__ = [
    "encode_unsigned", "decode_unsigned",
    "encode_signed", "decode_signed",
    "zigzag_encode", "zigzag_decode",
    "encoded_length", "encode_list", "decode_list",
]
