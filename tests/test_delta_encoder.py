"""Tests for delta_encoder."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from delta_encoder.delta_encoder import (
    analyze,
    decode_sequence,
    delta_decode,
    delta_encode,
    encode_sequence,
    varint_decode,
    varint_encode,
    zigzag_decode,
    zigzag_encode,
)


def test_delta_encode_decode():
    assert delta_encode([10, 13, 12, 20]) == [10, 3, -1, 8]
    assert delta_decode([10, 3, -1, 8]) == [10, 13, 12, 20]


def test_delta_empty_and_single():
    assert delta_encode([]) == []
    assert delta_decode([]) == []
    assert delta_encode([-7]) == [-7]
    assert delta_decode([-7]) == [-7]


def test_zigzag_mapping():
    assert [zigzag_encode(v) for v in (0, -1, 1, -2, 2)] == [0, 1, 2, 3, 4]
    assert [zigzag_decode(v) for v in (0, 1, 2, 3, 4)] == [0, -1, 1, -2, 2]


def test_zigzag_round_trip_large():
    for value in [10**18, -(10**18), 63, -64, 123456789]:
        assert zigzag_decode(zigzag_encode(value)) == value


def test_varint_known_encodings():
    assert varint_encode(0) == b"\x00"
    assert varint_encode(127) == b"\x7f"
    assert varint_encode(128) == b"\x80\x01"
    assert varint_encode(300) == b"\xac\x02"
    assert varint_encode(16384) == b"\x80\x80\x01"


def test_varint_round_trip_and_offset():
    data = varint_encode(300) + varint_encode(5)
    value, pos = varint_decode(data)
    assert (value, pos) == (300, 2)
    assert varint_decode(data, pos) == (5, 3)


def test_sequence_round_trip():
    for values in [[], [42], [1, 2, 3, 4, 5], [5, 4, 3, 2, 1],
                   [1_700_000_000 + 60 * i for i in range(50)],
                   [0, -1000, 1000, -1000, 0], [10**15, -(10**15)]]:
        assert decode_sequence(encode_sequence(values)) == values


def test_sequence_small_deltas_one_byte_each():
    # count header + first value (zigzag 2000 -> 2-byte varint) + 9 small deltas
    encoded = encode_sequence([1000 + i for i in range(10)])
    assert len(encoded) == 1 + 2 + 9


def test_analyze_compresses_timestamps():
    result = analyze([1_700_000_000 + 60 * i for i in range(20)])
    assert result["count"] == 20
    assert result["compression_ratio"] < 0.25
    assert result["round_trip_ok"] is True


def test_analyze_empty():
    result = analyze([])
    assert result["count"] == 0
    assert result["compression_ratio"] == 0.0
    assert result["round_trip_ok"] is True


def test_validation_types():
    with pytest.raises(ValueError):
        delta_encode("123")
    with pytest.raises(ValueError):
        delta_encode([1, "2", 3])
    with pytest.raises(ValueError):
        delta_encode([1, True])
    with pytest.raises(ValueError):
        zigzag_encode(1.5)
    with pytest.raises(ValueError):
        encode_sequence(None)


def test_validation_negative_unsigned():
    with pytest.raises(ValueError):
        varint_encode(-1)
    with pytest.raises(ValueError):
        zigzag_decode(-2)


def test_validation_varint_decode():
    with pytest.raises(ValueError):
        varint_decode(b"\x80")          # truncated
    with pytest.raises(ValueError):
        varint_decode(b"")
    with pytest.raises(ValueError):
        varint_decode(b"\x01", offset=5)
    with pytest.raises(ValueError):
        varint_decode("not bytes")


def test_validation_sequence_bytes():
    with pytest.raises(ValueError):
        decode_sequence(b"")                       # missing header
    with pytest.raises(ValueError):
        decode_sequence(bytes((3, 2)))             # promises 3, gives 1
    with pytest.raises(ValueError):
        decode_sequence(encode_sequence([1, 2]) + b"\x00")  # trailing
    with pytest.raises(ValueError):
        decode_sequence("not bytes")
