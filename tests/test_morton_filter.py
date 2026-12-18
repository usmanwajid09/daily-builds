"""Tests for morton_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from morton_filter.morton_filter import MortonFilter


def test_insert_and_contains():
    filt = MortonFilter(capacity=256)
    assert filt.insert("alice")
    assert "alice" in filt
    assert filt.contains("alice")


def test_absent_key_not_present():
    filt = MortonFilter(capacity=1024, fingerprint_bits=16)
    filt.insert("alice")
    assert "mallory" not in filt
    assert filt.count("mallory") == 0


def test_no_false_negatives_at_moderate_load():
    filt = MortonFilter(capacity=2048)
    keys = list(range(1400))
    assert all(filt.insert(k) for k in keys)
    assert all(k in filt for k in keys)


def test_count_tracks_repeated_inserts():
    filt = MortonFilter(capacity=256)
    for _ in range(5):
        filt.insert("hot-key")
    assert filt.count("hot-key") == 5
    assert len(filt) == 5
    assert filt.occupied_slots == 1


def test_delete_decrements_then_removes():
    filt = MortonFilter(capacity=256)
    filt.insert("x")
    filt.insert("x")
    assert filt.delete("x")
    assert "x" in filt
    assert filt.count("x") == 1
    assert filt.delete("x")
    assert "x" not in filt
    assert filt.occupied_slots == 0


def test_delete_absent_returns_false():
    filt = MortonFilter(capacity=256, fingerprint_bits=16)
    assert not filt.delete("never-inserted")


def test_delete_others_survive():
    filt = MortonFilter(capacity=2048)
    keys = list(range(1000))
    for k in keys:
        filt.insert(k)
    for k in keys[::2]:
        assert filt.delete(k)
    assert all(k in filt for k in keys[1::2])


def test_reinsert_after_delete():
    filt = MortonFilter(capacity=256)
    filt.insert("x")
    filt.delete("x")
    assert filt.insert("x")
    assert filt.count("x") == 1


def test_counter_saturates():
    filt = MortonFilter(capacity=256, counter_bits=2)  # max count 3
    for _ in range(10):
        filt.insert("x")
    assert filt.count("x") == 3


def test_low_false_positive_rate():
    filt = MortonFilter(capacity=2048, fingerprint_bits=12)
    for k in range(1000):
        filt.insert(k)
    false_positives = sum(k in filt for k in range(100_000, 110_000))
    assert false_positives < 100  # expected well under 1%


def test_full_table_insert_returns_false_not_corrupt():
    filt = MortonFilter(capacity=64, block_size=8, window_blocks=8)
    inserted = [k for k in range(500) if filt.insert(k)]
    assert 0 < len(inserted) <= 64
    # Everything that reported success is still findable.
    assert all(k in filt for k in inserted)


def test_capacity_rounded_to_blocks_and_load_factor():
    filt = MortonFilter(capacity=100, block_size=8, window_blocks=4)
    assert filt.capacity == 104
    assert filt.num_blocks == 13
    assert filt.load_factor == 0.0
    filt.insert("a")
    assert filt.load_factor == pytest.approx(1 / 104)


def test_bits_per_slot():
    filt = MortonFilter(
        capacity=1024, fingerprint_bits=12, counter_bits=4, window_blocks=8
    )
    # 12 fingerprint + 4 counter + 3 displacement bits.
    assert filt.bits_per_slot == 19


def test_mixed_item_types():
    filt = MortonFilter(capacity=256)
    for item in ("text", 42, b"bytes", -1):
        assert filt.insert(item)
        assert item in filt


def test_invalid_capacity_and_block_size():
    with pytest.raises(ValueError):
        MortonFilter(capacity=0)
    with pytest.raises(ValueError):
        MortonFilter(block_size=0)
    with pytest.raises(TypeError):
        MortonFilter(capacity="1024")


def test_invalid_bit_widths():
    with pytest.raises(ValueError):
        MortonFilter(fingerprint_bits=3)
    with pytest.raises(ValueError):
        MortonFilter(counter_bits=0)
    with pytest.raises(ValueError):
        MortonFilter(counter_bits=9)


def test_window_larger_than_table_rejected():
    with pytest.raises(ValueError):
        MortonFilter(capacity=64, block_size=8, window_blocks=9)


def test_invalid_item_types():
    filt = MortonFilter(capacity=256)
    with pytest.raises(TypeError):
        filt.insert(1.5)
    with pytest.raises(TypeError):
        filt.insert(True)
    with pytest.raises(ValueError):
        filt.insert("")
