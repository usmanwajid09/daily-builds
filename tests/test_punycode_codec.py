"""Tests for punycode_codec (stdlib punycode/idna codecs as oracle)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from punycode_codec.punycode_codec import decode, decode_raw, encode, encode_raw

LABELS = ["münchen", "bücher", "日本語", "mañana", "한국어",
          "привет", "ελληνικά", "テスト", "例え", "aüb"]


def test_known_label_vectors():
    assert encode("münchen") == "xn--mnchen-3ya"
    assert encode("bücher") == "xn--bcher-kva"
    assert encode("日本語") == "xn--wgv71a119e"
    assert encode("mañana") == "xn--maana-pta"


def test_decode_known_labels():
    assert decode("xn--mnchen-3ya") == "münchen"
    assert decode("xn--bcher-kva") == "bücher"
    assert decode("xn--wgv71a119e") == "日本語"


def test_ascii_label_passes_through():
    assert encode("example") == "example"
    assert decode("example") == "example"
    assert encode("a-b-c") == "a-b-c"


def test_matches_idna_oracle():
    for label in LABELS:
        assert encode(label).encode("ascii") == label.encode("idna")
        assert decode(label.encode("idna")) == label


def test_raw_matches_punycode_oracle():
    for label in LABELS + ["☃-⌘", ""]:
        assert encode_raw(label).encode("ascii") == label.encode("punycode")
        assert decode_raw(label.encode("punycode")) == label


def test_raw_ascii_gets_trailing_delimiter():
    # Bare RFC 3492: basic chars copied, then '-' even if nothing follows.
    assert encode_raw("abc") == "abc-"
    assert decode_raw("abc-") == "abc"


def test_roundtrip_labels():
    for label in LABELS:
        assert decode(encode(label)) == label


def test_roundtrip_mixed_scripts():
    # Round-trip only: the idna codec also applies nameprep
    # (case-folding/normalisation), which raw punycode does not.
    for label in ("café☕", "naïve-日本", "Ωμέγα", "Москва-2026"):
        assert decode(encode(label)) == label


def test_prefix_case_insensitive():
    assert decode("XN--mnchen-3ya") == "münchen"
    assert decode("Xn--bcher-kva") == "bücher"
    # The basic (copied) part keeps its case, per RFC 3492.
    assert decode("xn--MNCHEN-3ya") == "MüNCHEN"


def test_empty_label_rejected():
    with pytest.raises(ValueError):
        encode("")
    with pytest.raises(ValueError):
        decode("")


def test_dotted_domain_rejected():
    with pytest.raises(ValueError):
        encode("münchen.de")
    with pytest.raises(ValueError):
        decode("xn--mnchen-3ya.de")


def test_whitespace_and_controls_rejected():
    for bad in ("mün chen", "bücher\n", "\t日本語"):
        with pytest.raises(ValueError):
            encode(bad)


def test_overlong_label_rejected():
    with pytest.raises(ValueError):
        encode("ü" * 60)
    with pytest.raises(ValueError):
        encode("a" * 64)


def test_invalid_punycode_rejected():
    with pytest.raises(ValueError):
        decode("xn--")               # prefix, no payload
    with pytest.raises(ValueError):
        decode_raw("bcher-kv!")      # '!' is not a punycode digit
    with pytest.raises(ValueError):
        decode_raw("ücher-kva")      # non-ASCII input
    with pytest.raises(ValueError):
        decode("münchen")            # non-ASCII without xn-- prefix


def test_wrong_types_rejected():
    with pytest.raises(ValueError):
        encode(123)
    with pytest.raises(ValueError):
        decode_raw(None)
