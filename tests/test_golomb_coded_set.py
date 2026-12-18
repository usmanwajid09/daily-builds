"""Tests for golomb_coded_set."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from golomb_coded_set.golomb_coded_set import GolombCodedSet


def test_no_false_negatives_ints():
    gcs = GolombCodedSet(range(500), p=10)
    assert all(i in gcs for i in range(500))


def test_no_false_negatives_strings():
    keys = [f"tx-{i}" for i in range(300)]
    gcs = GolombCodedSet(keys, p=12)
    assert all(k in gcs for k in keys)


def test_no_false_negatives_mixed_types():
    keys = [b"\x00\x01", "text", 42, -7]
    gcs = GolombCodedSet(keys, p=8)
    assert all(k in gcs for k in keys)


def test_low_false_positive_rate():
    gcs = GolombCodedSet(range(500), p=10)
    false_positives = sum(i in gcs for i in range(100_000, 105_000))
    assert false_positives < 25  # expected ~5


def test_empty_set():
    gcs = GolombCodedSet([])
    assert len(gcs) == 0
    assert "anything" not in gcs
    assert gcs.bits_per_item == 0.0
    assert gcs.to_bytes() == b""


def test_single_item():
    gcs = GolombCodedSet(["only"], p=10)
    assert "only" in gcs
    assert len(gcs) == 1


def test_duplicates_ignored():
    gcs = GolombCodedSet(["a", "a", "b", "a"])
    assert len(gcs) == 2
    assert "a" in gcs and "b" in gcs


def test_bits_per_item_about_p_plus_two():
    gcs = GolombCodedSet(range(2000), p=10)
    assert 10.0 < gcs.bits_per_item < 13.0


def test_larger_p_more_bits_fewer_false_positives():
    keys = range(500)
    probes = range(50_000, 55_000)
    coarse = GolombCodedSet(keys, p=4)
    fine = GolombCodedSet(keys, p=14)
    assert fine.bits_per_item > coarse.bits_per_item
    assert sum(x in fine for x in probes) <= sum(x in coarse for x in probes)


def test_decoded_values_sorted_and_in_range():
    n, p = 400, 10
    gcs = GolombCodedSet(range(n), p=p)
    values = gcs.decode_values()
    assert values == sorted(values)
    assert len(values) == gcs.num_values <= n
    assert all(0 <= v < (n << p) for v in values)


def test_encoded_bytes_match_bit_length():
    gcs = GolombCodedSet(range(500), p=10)
    assert len(gcs.to_bytes()) == (gcs.bit_length + 7) // 8
    assert gcs.bit_length == round(gcs.bits_per_item * len(gcs))


def test_contains_method_and_len():
    gcs = GolombCodedSet(range(100))
    assert len(gcs) == 100
    assert gcs.contains(50)


def test_expected_false_positive_rate():
    gcs = GolombCodedSet(range(10), p=10)
    assert gcs.expected_false_positive_rate == pytest.approx(2 ** -10)


def test_invalid_p_value():
    with pytest.raises(ValueError):
        GolombCodedSet([1], p=0)
    with pytest.raises(ValueError):
        GolombCodedSet([1], p=25)


def test_invalid_p_type():
    with pytest.raises(TypeError):
        GolombCodedSet([1], p="10")


def test_invalid_item_types():
    with pytest.raises(TypeError):
        GolombCodedSet([1.5])
    with pytest.raises(TypeError):
        GolombCodedSet([True])
    gcs = GolombCodedSet([1, 2, 3])
    with pytest.raises(TypeError):
        _ = None in gcs


def test_empty_string_item_rejected():
    with pytest.raises(ValueError):
        GolombCodedSet([""])
    with pytest.raises(ValueError):
        GolombCodedSet([b""])


def test_string_items_argument_rejected():
    with pytest.raises(TypeError):
        GolombCodedSet("abc")
