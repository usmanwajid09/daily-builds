"""Morse code codec with timing generation."""

from .morse_code_codec import (
    CHAR_TO_MORSE,
    MORSE_TO_CHAR,
    PROSIGNS,
    decode,
    decode_morse,
    encode,
    encode_morse,
    signal_durations,
    timing_units,
    total_duration_ms,
    unit_ms,
    wpm_from_unit_ms,
)

__all__ = [
    "CHAR_TO_MORSE", "MORSE_TO_CHAR", "PROSIGNS",
    "encode", "decode", "encode_morse", "decode_morse",
    "unit_ms", "wpm_from_unit_ms",
    "timing_units", "signal_durations", "total_duration_ms",
]
