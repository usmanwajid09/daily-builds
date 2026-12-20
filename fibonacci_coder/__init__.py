"""Fibonacci (Zeckendorf) coding for positive integers."""

from .fibonacci_coder import (
    analyze, decode, decode_prefix, decode_sequence, encode,
    encode_sequence, zeckendorf,
)

__all__ = ["analyze", "decode", "decode_prefix", "decode_sequence",
           "encode", "encode_sequence", "zeckendorf"]
