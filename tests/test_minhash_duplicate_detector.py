"""Tests for minhash_duplicate_detector."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minhash_duplicate_detector.model import MinHashDuplicateDetector

DOC_A = ("The quick brown fox jumps over the lazy dog near the river "
         "bank on a bright sunny morning in the month of June.")
DOC_B = ("The quick brown fox jumps over the lazy dog near the river "
         "bank on a bright sunny morning in the month of July.")
DOC_C = ("Quantum computers use qubits and superposition to perform "
         "certain calculations far faster than classical machines.")


@pytest.fixture
def detector():
    det = MinHashDuplicateDetector()
    det.add_document("a", DOC_A)
    det.add_document("b", DOC_B)
    det.add_document("c", DOC_C)
    return det


def test_identical_documents_estimate_one():
    det = MinHashDuplicateDetector()
    det.add_document("x", DOC_A)
    det.add_document("y", DOC_A)
    est = det.jaccard_estimate(det.signature("x"), det.signature("y"))
    assert est == pytest.approx(1.0)


def test_near_duplicate_high_estimate(detector):
    est = detector.jaccard_estimate(detector.signature("a"),
                                    detector.signature("b"))
    assert est > 0.5


def test_unrelated_documents_low_estimate(detector):
    est = detector.jaccard_estimate(detector.signature("a"),
                                    detector.signature("c"))
    assert est < 0.3


def test_find_duplicates_finds_near_pair(detector):
    dups = detector.find_duplicates(threshold=0.5)
    pairs = {(d["doc_a"], d["doc_b"]) for d in dups}
    assert ("a", "b") in pairs
    assert all(d["estimated_jaccard"] >= 0.5 for d in dups)


def test_find_duplicates_excludes_unrelated(detector):
    dups = detector.find_duplicates(threshold=0.5)
    pairs = {(d["doc_a"], d["doc_b"]) for d in dups}
    assert ("a", "c") not in pairs
    assert ("b", "c") not in pairs


def test_exact_jaccard_matches_shingles(detector):
    exact = detector.exact_jaccard("a", "b")
    assert 0.5 < exact < 1.0
    assert detector.exact_jaccard("a", "a") == pytest.approx(1.0)
    assert detector.exact_jaccard("a", "c") == pytest.approx(0.0)


def test_candidate_pairs_include_near_duplicate(detector):
    assert ("a", "b") in detector.candidate_pairs()


def test_empty_text_raises():
    det = MinHashDuplicateDetector()
    with pytest.raises(ValueError):
        det.add_document("x", "")
    with pytest.raises(ValueError):
        det.add_document("x", "   ")


def test_duplicate_id_raises(detector):
    with pytest.raises(ValueError):
        detector.add_document("a", DOC_C)


def test_unknown_id_raises(detector):
    with pytest.raises(ValueError):
        detector.signature("nope")
    with pytest.raises(ValueError):
        detector.exact_jaccard("a", "nope")


def test_bad_num_perm_raises():
    with pytest.raises(ValueError):
        MinHashDuplicateDetector(num_perm=63, num_bands=16)
    with pytest.raises(ValueError):
        MinHashDuplicateDetector(num_perm=0)


def test_bad_threshold_raises(detector):
    with pytest.raises(ValueError):
        detector.find_duplicates(threshold=0)
    with pytest.raises(ValueError):
        detector.find_duplicates(threshold=1.5)


def test_signature_length(detector):
    assert len(detector.signature("a")) == 64


def test_jaccard_estimate_validates_lengths():
    with pytest.raises(ValueError):
        MinHashDuplicateDetector.jaccard_estimate([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        MinHashDuplicateDetector.jaccard_estimate([], [])
