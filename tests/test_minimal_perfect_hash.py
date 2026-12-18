"""Tests for minimal_perfect_hash."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from minimal_perfect_hash.minimal_perfect_hash import MinimalPerfectHash


def test_bijection_small():
    keys = ["def", "class", "return", "if", "else"]
    mph = MinimalPerfectHash(keys)
    assert sorted(mph.hash(k) for k in keys) == list(range(len(keys)))


def test_bijection_ints():
    keys = list(range(500))
    mph = MinimalPerfectHash(keys)
    assert sorted(mph.hash(k) for k in keys) == list(range(500))


def test_bijection_strings_large():
    keys = [f"key-{i}" for i in range(2000)]
    mph = MinimalPerfectHash(keys)
    assert mph.verify(keys)


def test_bijection_mixed_types():
    keys = [b"\x00\x01", "text", 42, -7, "another"]
    mph = MinimalPerfectHash(keys)
    assert mph.verify(keys)


def test_single_key_hashes_to_zero():
    mph = MinimalPerfectHash(["only"])
    assert mph.hash("only") == 0
    assert len(mph) == 1


def test_duplicates_ignored():
    mph = MinimalPerfectHash(["a", "a", "b", "a"])
    assert len(mph) == 2
    assert mph.verify(["a", "b"])


def test_hash_in_range_for_non_members():
    mph = MinimalPerfectHash([f"key-{i}" for i in range(100)])
    for probe in ("nope", 12345, b"other"):
        assert 0 <= mph.hash(probe) < 100


def test_callable_interface():
    keys = list(range(50))
    mph = MinimalPerfectHash(keys)
    assert mph(7) == mph.hash(7)


def test_deterministic_construction():
    keys = [f"key-{i}" for i in range(300)]
    first = MinimalPerfectHash(keys)
    second = MinimalPerfectHash(keys)
    assert [first.hash(k) for k in keys] == [second.hash(k) for k in keys]
    assert first.displacements == second.displacements


def test_verify_rejects_wrong_sets():
    mph = MinimalPerfectHash(["a", "b", "c"])
    assert not mph.verify(["a", "b"])          # wrong length
    assert not mph.verify(["a", "a", "a"])     # duplicates collide


def test_bucket_count_and_displacements():
    mph = MinimalPerfectHash(range(300), avg_bucket_size=3)
    assert mph.num_buckets == 100
    assert len(mph.displacements) == 100
    assert mph.max_displacement == max(mph.displacements)


def test_bits_per_item_is_small():
    mph = MinimalPerfectHash([f"key-{i}" for i in range(2000)])
    assert 0 < mph.bits_per_item < 8


def test_various_bucket_sizes():
    keys = [f"key-{i}" for i in range(400)]
    for lam in (1, 2, 3, 4):
        mph = MinimalPerfectHash(keys, avg_bucket_size=lam)
        assert mph.verify(keys)


def test_empty_items_rejected():
    with pytest.raises(ValueError):
        MinimalPerfectHash([])


def test_invalid_bucket_size():
    with pytest.raises(ValueError):
        MinimalPerfectHash([1], avg_bucket_size=0)
    with pytest.raises(ValueError):
        MinimalPerfectHash([1], avg_bucket_size=9)
    with pytest.raises(TypeError):
        MinimalPerfectHash([1], avg_bucket_size="3")


def test_invalid_item_types():
    with pytest.raises(TypeError):
        MinimalPerfectHash([1.5])
    with pytest.raises(TypeError):
        MinimalPerfectHash([True])
    mph = MinimalPerfectHash([1, 2, 3])
    with pytest.raises(TypeError):
        mph.hash(None)


def test_empty_string_item_rejected():
    with pytest.raises(ValueError):
        MinimalPerfectHash([""])


def test_string_items_argument_rejected():
    with pytest.raises(TypeError):
        MinimalPerfectHash("abc")
