"""Elias gamma coding for positive integers."""

from .elias_gamma_coder import (
    analyze, code_length, decode, decode_prefix, decode_sequence,
    encode, encode_sequence,
)

__all__ = ["analyze", "code_length", "decode", "decode_prefix",
           "decode_sequence", "encode", "encode_sequence"]
