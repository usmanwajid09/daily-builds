"""Tests for simhash_duplicate_detector.simhash."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from simhash_duplicate_detector.simhash import (
    DuplicateDetector, hamming_distance, similarity, simhash, tokenize)

NEWS_A = ("The city council approved the new budget for road repairs "
          "and public transport on Tuesday evening")
NEWS_B = ("The city council approved the new budget for road repairs "
          "and public transport on Tuesday night")
SPORTS = "The football team scored three goals to win the championship"


def test_tokenize():
    assert tokenize("Hello, HELLO world!") == ["hello", "hello", "world"]


def test_tokenize_rejects_bad_input():
    with pytest.raises(TypeError):
        tokenize(3)
    with pytest.raises(ValueError):
        tokenize("!!! ???")


def test_identical_text_same_fingerprint():
    assert simhash(NEWS_A) == simhash(NEWS_A.lower() + "!")
    assert hamming_distance(simhash(NEWS_A), simhash(NEWS_A)) == 0


def test_fingerprint_within_bits():
    assert 0 <= simhash(NEWS_A, bits=32) < 2 ** 32
    assert 0 <= simhash(NEWS_A) < 2 ** 64


def test_near_duplicate_closer_than_unrelated():
    near = hamming_distance(simhash(NEWS_A), simhash(NEWS_B))
    far = hamming_distance(simhash(NEWS_A), simhash(SPORTS))
    assert near < far
    assert near <= 10


def test_token_iterable_input():
    assert simhash(["cat", "dog"]) == simhash("cat dog")


def test_word_order_irrelevant():
    assert simhash("cat dog bird") == simhash("bird cat dog")


def test_similarity_bounds():
    assert similarity(0, 0) == 1.0
    assert similarity(0, 2 ** 64 - 1) == 0.0
    assert 0 < similarity(simhash(NEWS_A), simhash(NEWS_B)) < 1


def test_hamming_validation():
    with pytest.raises(ValueError):
        hamming_distance(-1, 0)
    with pytest.raises(ValueError):
        hamming_distance(0, 2 ** 64)
    with pytest.raises(TypeError):
        hamming_distance("x", 0)


def test_bits_validation():
    with pytest.raises(ValueError):
        simhash("hello world", bits=4)
    with pytest.raises(TypeError):
        simhash("hello world", bits="64")


def test_detector_pairs():
    det = DuplicateDetector([("a", NEWS_A), ("b", NEWS_B), ("c", SPORTS)],
                            max_distance=10)
    pairs = det.duplicate_pairs()
    assert [(a, b) for a, b, _ in pairs] == [("a", "b")]


def test_detector_query_and_is_duplicate():
    det = DuplicateDetector([("a", NEWS_A)], max_distance=10)
    hits = det.query(NEWS_B)
    assert hits and hits[0][0] == "a"
    assert det.is_duplicate(NEWS_A)
    assert not det.is_duplicate(SPORTS, max_distance=3)


def test_detector_add_replace_and_len():
    det = DuplicateDetector()
    det.add("x", NEWS_A)
    det.add("x", SPORTS)
    assert len(det) == 1
    assert det.fingerprints["x"] == simhash(SPORTS)


def test_detector_validation():
    with pytest.raises(ValueError):
        DuplicateDetector(max_distance=100)
    det = DuplicateDetector()
    with pytest.raises(ValueError):
        det.add("", NEWS_A)
    with pytest.raises(ValueError):
        det.query(NEWS_A, max_distance=-1)
