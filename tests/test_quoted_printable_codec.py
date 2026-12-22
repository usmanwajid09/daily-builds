"""Tests for quoted_printable_codec (quopri as loose oracle)."""

import os
import quopri
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from quoted_printable_codec.quoted_printable_codec import MAX_LINE, decode, encode


def test_plain_ascii_unchanged():
    assert encode(b"hello world") == b"hello world"
    assert decode(b"hello world") == b"hello world"


def test_empty():
    assert encode(b"") == b""
    assert decode(b"") == b""


def test_non_ascii_escaped_as_hex():
    assert encode("café".encode("utf-8")) == b"caf=C3=A9"
    assert decode(b"caf=C3=A9") == "café".encode("utf-8")


def test_equals_sign_escaped():
    assert encode(b"a=b") == b"a=3Db"
    assert decode(b"a=3Db") == b"a=b"


def test_control_and_high_bytes_escaped():
    assert encode(b"\x00\x01\x7f\xff") == b"=00=01=7F=FF"
    assert decode(b"=00=01=7f=ff") == b"\x00\x01\x7f\xff"  # lowercase hex ok


def test_trailing_whitespace_encoded():
    assert encode(b"trailing  \nnext") == b"trailing=20=20\nnext"
    assert encode(b"tab\t\n") == b"tab=09\n"
    assert encode(b"ends with space ") == b"ends with space=20"
    assert decode(encode(b"trailing  \nnext")) == b"trailing  \nnext"


def test_midline_whitespace_literal():
    assert encode(b"a b\tc") == b"a b\tc"


def test_soft_breaks_keep_lines_within_76():
    data = b"word " * 60
    encoded = encode(data)
    assert b"=\n" in encoded
    assert all(len(line) <= MAX_LINE for line in encoded.split(b"\n"))
    assert decode(encoded) == data


def test_no_line_ends_with_literal_whitespace():
    for data in (b"a " * 100, b"a" + b" " * 100 + b"b", b"x " * 77):
        encoded = encode(data)
        for line in encoded.split(b"\n"):
            assert not line.endswith((b" ", b"\t")), line
        assert decode(encoded) == data


def test_decode_soft_breaks():
    assert decode(b"abc=\ndef") == b"abcdef"
    assert decode(b"abc=\r\ndef") == b"abcdef"


def test_line_breaks_preserved():
    assert encode(b"one\ntwo\r\nthree\n") == b"one\ntwo\r\nthree\n"
    assert decode(encode(b"one\ntwo\r\nthree\n")) == b"one\ntwo\r\nthree\n"


def test_lone_cr_escaped():
    assert encode(b"a\rb") == b"a=0Db"
    assert decode(b"a=0Db") == b"a\rb"


def test_roundtrip_all_byte_values():
    data = bytes(range(256)) * 3
    encoded = encode(data)
    assert all(len(line) <= MAX_LINE for line in encoded.split(b"\n"))
    assert decode(encoded) == data


def test_roundtrip_random():
    rng = random.Random(4)
    for n in (1, 10, 100, 1000):
        data = bytes(rng.randrange(256) for _ in range(n))
        assert decode(encode(data)) == data


def test_quopri_oracle_agrees_on_decode():
    # Our output must decode identically under quopri, and quopri's
    # output (for inputs it escapes fully) under ours.
    for data in (b"hello world", "café résumé".encode("utf-8"),
                 b"a=b=c", bytes(range(256))):
        assert quopri.decodestring(encode(data)) == data
        assert decode(quopri.encodestring(data)) == data


def test_bare_equals_rejected():
    for bad in (b"a=b", b"abc=", b"abc=Z", b"abc=1", b"=xy"):
        with pytest.raises(ValueError):
            decode(bad)


def test_wrong_types_rejected():
    with pytest.raises(ValueError):
        encode("café")
    with pytest.raises(ValueError):
        decode(76)
