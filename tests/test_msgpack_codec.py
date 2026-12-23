"""Tests for msgpack_codec (MessagePack spec examples)."""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from msgpack_codec.msgpack_codec import decode, encode


def test_spec_example_map():
    value = {"compact": True, "schema": 0}
    assert encode(value).hex() == "82a7636f6d70616374c3a6736368656d6100"
    assert decode(bytes.fromhex(
        "82a7636f6d70616374c3a6736368656d6100")) == value


def test_fixint_and_small_values():
    assert encode(0) == b"\x00"
    assert encode(127) == b"\x7f"
    assert encode(-1) == b"\xff"
    assert encode(-32) == b"\xe0"
    assert encode(None) == b"\xc0"
    assert encode(False) == b"\xc2"
    assert encode(True) == b"\xc3"
    for value in (0, 42, 127, -1, -32, None, True, False):
        assert decode(encode(value)) == value


def test_unsigned_int_widths():
    assert encode(128).hex() == "cc80"
    assert encode(255).hex() == "ccff"
    assert encode(256).hex() == "cd0100"
    assert encode(65535).hex() == "cdffff"
    assert encode(65536).hex() == "ce00010000"
    assert encode(2**32 - 1).hex() == "ceffffffff"
    assert encode(2**32).hex() == "cf0000000100000000"
    assert encode(2**64 - 1).hex() == "cfffffffffffffffff"


def test_signed_int_widths():
    assert encode(-33).hex() == "d0df"
    assert encode(-128).hex() == "d080"
    assert encode(-129).hex() == "d1ff7f"
    assert encode(-32768).hex() == "d18000"
    assert encode(-32769).hex() == "d2ffff7fff"
    assert encode(-(2**31)).hex() == "d280000000"
    assert encode(-(2**31) - 1).hex() == "d3ffffffff7fffffff"
    assert encode(-(2**63)).hex() == "d38000000000000000"


def test_int_decode_all_widths():
    for hex_text, value in [("cc80", 128), ("cd0100", 256),
                            ("ce00010000", 65536),
                            ("cf0000000100000000", 2**32),
                            ("d0df", -33), ("d1ff7f", -129),
                            ("d2ffff7fff", -32769),
                            ("d38000000000000000", -(2**63))]:
        assert decode(bytes.fromhex(hex_text)) == value


def test_float_encode_decode():
    assert encode(1.0).hex() == "cb3ff0000000000000"
    assert decode(encode(3.14)) == 3.14
    assert decode(b"\xca" + struct.pack(">f", 1.5)) == 1.5   # float32
    assert decode(bytes.fromhex("ca42f60000")) == 123.0


def test_string_widths():
    assert encode("").hex() == "a0"
    assert encode("hello").hex() == "a568656c6c6f"
    assert encode("a" * 31)[0] == 0xBF          # max fixstr
    encoded = encode("a" * 32)
    assert encoded[:2] == b"\xd9\x20"           # str8
    assert decode(encoded) == "a" * 32
    encoded = encode("b" * 256)
    assert encoded[:3] == b"\xda\x01\x00"       # str16
    assert decode(encoded) == "b" * 256
    encoded = encode("c" * 65536)
    assert encoded[:5] == b"\xdb\x00\x01\x00\x00"  # str32
    assert decode(encoded) == "c" * 65536
    assert decode(encode("üñïçødé ✓")) == "üñïçødé ✓"


def test_bin_widths():
    assert encode(b"").hex() == "c400"
    assert encode(b"\x01\x02").hex() == "c4020102"
    encoded = encode(bytes(256))
    assert encoded[:3] == b"\xc5\x01\x00"       # bin16
    assert decode(encoded) == bytes(256)
    encoded = encode(bytes(65536))
    assert encoded[:5] == b"\xc6\x00\x01\x00\x00"  # bin32
    assert decode(encoded) == bytes(65536)
    # bin and str stay distinct
    assert decode(encode(b"hi")) == b"hi"
    assert decode(encode("hi")) == "hi"


def test_array_and_map_widths():
    assert encode([]).hex() == "90"
    assert encode([1, 2, 3]).hex() == "93010203"
    assert encode(list(range(15)))[0] == 0x9F   # max fixarray
    encoded = encode(list(range(16)))
    assert encoded[:3] == b"\xdc\x00\x10"       # array16
    assert decode(encoded) == list(range(16))
    encoded = encode([0] * 65536)
    assert encoded[:5] == b"\xdd\x00\x01\x00\x00"  # array32
    assert decode(encoded) == [0] * 65536
    assert encode({}).hex() == "80"
    assert encode({i: i for i in range(15)})[0] == 0x8F
    encoded = encode({i: i for i in range(16)})
    assert encoded[:3] == b"\xde\x00\x10"       # map16
    assert decode(encoded) == {i: i for i in range(16)}


def test_nested_round_trip():
    doc = {"name": "Usman", "scores": [9, 8, 10], "active": True,
           "blob": b"\x00\xff", "ratio": 0.5, "note": None,
           7: {"deep": [False, -42]}}
    assert decode(encode(doc)) == doc
    assert decode(encode((1, 2))) == [1, 2]


def test_truncated_input_rejected():
    for bad in (b"", b"\xcc", b"\xcd\x01", b"\xa5hel", b"\x93\x01\x02",
                b"\x81\xa1a", b"\xcb\x00\x00", b"\xd9", b"\xc4\x05ab"):
        with pytest.raises(ValueError):
            decode(bad)


def test_trailing_bytes_rejected():
    with pytest.raises(ValueError, match="trailing"):
        decode(b"\x01\x02")
    with pytest.raises(ValueError, match="trailing"):
        decode(encode([1]) + b"\xc0")


def test_unknown_and_ext_types_rejected():
    with pytest.raises(ValueError, match="never used"):
        decode(b"\xc1")
    for marker in (0xC7, 0xC8, 0xC9, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
        with pytest.raises(ValueError, match="unsupported"):
            decode(bytes([marker]) + b"\x00" * 16)


def test_invalid_utf8_and_duplicate_keys_rejected():
    with pytest.raises(ValueError, match="UTF-8"):
        decode(b"\xa2\xff\xfe")
    with pytest.raises(ValueError, match="duplicate"):
        decode(bytes.fromhex("8201020103"))     # {1: 2, 1: 3}
    with pytest.raises(ValueError, match="unhashable"):
        decode(bytes.fromhex("81910102"))       # {[1]: 2}


def test_out_of_range_and_unsupported_encode():
    with pytest.raises(ValueError):
        encode(2**64)
    with pytest.raises(ValueError):
        encode(-(2**63) - 1)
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
        decode(b"\x91" * 150 + b"\x00")
