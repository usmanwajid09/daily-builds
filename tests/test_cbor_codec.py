"""Tests for cbor_codec (RFC 8949 Appendix A vectors)."""

import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from cbor_codec.cbor_codec import Tag, decode, encode

# RFC 8949 Appendix A examples (subset, exact hex).
VECTORS = [
    (0, "00"), (1, "01"), (10, "0a"), (23, "17"), (24, "1818"),
    (25, "1819"), (100, "1864"), (1000, "1903e8"),
    (1000000, "1a000f4240"), (1000000000000, "1b000000e8d4a51000"),
    (-1, "20"), (-10, "29"), (-100, "3863"), (-1000, "3903e7"),
    (b"", "40"), (b"\x01\x02\x03\x04", "4401020304"),
    ("", "60"), ("a", "6161"), ("IETF", "6449455446"),
    ('"\\', "62225c"), ("ü", "62c3bc"),
    ([], "80"), ([1, 2, 3], "83010203"),
    ([1, [2, 3], [4, 5]], "8301820203820405"),
    (list(range(1, 26)), "98190102030405060708090a0b0c0d0e0f101112131415"
                         "161718181819"),
    ({}, "a0"), ({1: 2, 3: 4}, "a201020304"),
    ({"a": 1, "b": [2, 3]}, "a26161016162820203"),
    (["a", {"b": "c"}], "826161a161626163"),
    (False, "f4"), (True, "f5"), (None, "f6"),
]


def test_rfc8949_encode_vectors():
    for value, hex_text in VECTORS:
        assert encode(value).hex() == hex_text, value


def test_rfc8949_decode_vectors():
    for value, hex_text in VECTORS:
        assert decode(bytes.fromhex(hex_text)) == value, hex_text


def test_shortest_form_boundaries():
    assert encode(255).hex() == "18ff"
    assert encode(256).hex() == "190100"
    assert encode(65535).hex() == "19ffff"
    assert encode(65536).hex() == "1a00010000"
    assert encode(2**32 - 1).hex() == "1affffffff"
    assert encode(2**32).hex() == "1b0000000100000000"
    assert encode(2**64 - 1).hex() == "1bffffffffffffffff"
    assert encode(-(2**64)).hex() == "3bffffffffffffffff"


def test_float64_encode():
    assert encode(1.1).hex() == "fb3ff199999999999a"
    assert encode(-4.1).hex() == "fbc010666666666666"
    assert decode(encode(3.14)) == 3.14


def test_float16_and_float32_decode():
    assert decode(bytes.fromhex("f93c00")) == 1.0
    assert decode(bytes.fromhex("f93e00")) == 1.5
    assert decode(bytes.fromhex("f97e00")) != decode(bytes.fromhex("f97e00"))  # NaN
    assert decode(bytes.fromhex("f97c00")) == math.inf
    assert decode(bytes.fromhex("f9fc00")) == -math.inf
    assert decode(bytes.fromhex("fa47c35000")) == 100000.0
    assert decode(b"\xfa" + struct.pack(">f", 1.1)) == pytest.approx(1.1)


def test_tag_round_trip():
    tagged = Tag(1, 1363896240)
    assert encode(tagged).hex() == "c11a514b67b0"
    assert decode(bytes.fromhex("c11a514b67b0")) == tagged
    assert decode(encode(Tag(32, "https://example.com"))) == \
        Tag(32, "https://example.com")
    with pytest.raises(ValueError):
        Tag(-1, "x")
    with pytest.raises(ValueError):
        Tag(True, "x")


def test_deterministic_map_ordering():
    a = encode({"b": 2, "a": 1, 10: "x", 2: "y"})
    b = encode({2: "y", "a": 1, 10: "x", "b": 2})
    assert a == b
    assert decode(a) == {"a": 1, "b": 2, 2: "y", 10: "x"}


def test_nested_round_trip():
    doc = {"name": "Usman", "scores": [9, 8, 10], "active": True,
           "blob": b"\x00\xff", "ratio": 0.5, "note": None,
           7: {"deep": [False, -42]}}
    assert decode(encode(doc)) == doc
    assert decode(encode((1, 2))) == [1, 2]  # tuples encode as arrays


def test_bytearray_and_memoryview_inputs():
    assert encode(bytearray(b"ab")) == encode(b"ab")
    assert decode(bytearray.fromhex("83010203")) == [1, 2, 3]
    assert decode(memoryview(bytes.fromhex("6161"))) == "a"


def test_truncated_input_rejected():
    for bad in (b"", b"\x18", b"\x19\x01", b"\x62a", b"\x83\x01\x02",
                b"\xa1\x61a", b"\xfb\x00\x00", b"\xc1"):
        with pytest.raises(ValueError):
            decode(bad)


def test_trailing_bytes_rejected():
    with pytest.raises(ValueError, match="trailing"):
        decode(b"\x01\x02")
    with pytest.raises(ValueError, match="trailing"):
        decode(encode("a") + b"\x00")


def test_indefinite_length_rejected():
    for bad in ("5f42010243030405ff", "7f657374726561646d696e67ff",
                "9fff", "bf616101ff", "ff"):
        with pytest.raises(ValueError):
            decode(bytes.fromhex(bad))


def test_invalid_utf8_and_simple_values_rejected():
    with pytest.raises(ValueError, match="UTF-8"):
        decode(b"\x62\xff\xfe")
    with pytest.raises(ValueError):
        decode(b"\xf7")       # undefined
    with pytest.raises(ValueError):
        decode(b"\xf8\x20")   # unassigned simple value
    with pytest.raises(ValueError):
        decode(b"\x1c")       # reserved additional info


def test_duplicate_and_unhashable_keys_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        decode(bytes.fromhex("a201020103"))  # {1: 2, 1: 3}
    with pytest.raises(ValueError, match="unhashable"):
        decode(bytes.fromhex("a1810102"))    # {[1]: 2}


def test_out_of_range_and_unsupported_encode():
    with pytest.raises(ValueError):
        encode(2**64)
    with pytest.raises(ValueError):
        encode(-(2**64) - 1)
    with pytest.raises(ValueError):
        encode({1, 2})
    with pytest.raises(ValueError):
        encode(object())
    with pytest.raises(ValueError):
        decode("not bytes")


def test_deep_nesting_guard():
    value = current = []
    for _ in range(150):
        child = []
        current.append(child)
        current = child
    with pytest.raises(ValueError, match="nesting"):
        encode(value)
    with pytest.raises(ValueError, match="nesting"):
        decode(b"\x81" * 150 + b"\x00")
