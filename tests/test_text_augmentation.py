"""Tests for text_augmentation.model."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from text_augmentation.model import (
    DEMO_KEEP_WORDS,
    DEMO_SENTENCE,
    SYNONYMS,
    TextAugmenter,
)


def test_augment_returns_n_variants():
    variants = TextAugmenter(seed=42).augment(DEMO_SENTENCE, n=4)
    assert len(variants) == 4
    assert all(isinstance(variant, str) for variant in variants)


def test_augment_keeps_key_words_in_every_variant():
    variants = TextAugmenter(seed=42).augment(
        DEMO_SENTENCE, n=4, keep_words=DEMO_KEEP_WORDS)
    for variant in variants:
        lowered = variant.lower()
        for word in DEMO_KEEP_WORDS:
            assert word in lowered, f"{word!r} missing from {variant!r}"


def test_augment_is_deterministic_for_same_seed():
    first = TextAugmenter(seed=7).augment(DEMO_SENTENCE, n=4,
                                          keep_words=DEMO_KEEP_WORDS)
    second = TextAugmenter(seed=7).augment(DEMO_SENTENCE, n=4,
                                           keep_words=DEMO_KEEP_WORDS)
    assert first == second


def test_synonym_swap_replaces_with_a_known_synonym():
    words = ["the", "quick", "fox"]
    swapped = TextAugmenter(seed=1).synonym_swap(words)
    assert swapped[1] in SYNONYMS["quick"]
    assert swapped[0] == "the" and swapped[2] == "fox"


def test_synonym_swap_never_touches_keep_words():
    words = ["learning", "python", "is", "fun"]
    for _ in range(20):
        swapped = TextAugmenter(seed=3).synonym_swap(
            words, keep_words={"python", "learning"})
        assert swapped[0] == "learning"
        assert swapped[1] == "python"


def test_random_deletion_never_drops_keep_words():
    words = DEMO_SENTENCE.lower().split()
    for _ in range(20):
        kept = TextAugmenter(seed=5).random_deletion(
            words, keep_words=DEMO_KEEP_WORDS, p=0.5)
        for word in DEMO_KEEP_WORDS:
            assert word in kept
        assert len(kept) >= 3


def test_random_deletion_keeps_at_least_half_the_words():
    words = DEMO_SENTENCE.lower().split()
    kept = TextAugmenter(seed=5).random_deletion(
        words, keep_words=DEMO_KEEP_WORDS, p=1.0)
    assert len(kept) >= (len(words) + 1) // 2


def test_random_swap_keeps_all_words():
    words = ["a", "b", "c", "d"]
    swapped = TextAugmenter(seed=2).random_swap(words)
    assert sorted(swapped) == sorted(words)


def test_random_insertion_adds_exactly_one_word():
    words = ["learning", "python", "is", "fun"]
    inserted = TextAugmenter(seed=4).random_insertion(words)
    assert len(inserted) == len(words) + 1
    for word in words:
        assert word in inserted


def test_augment_rejects_missing_keep_word():
    with pytest.raises(ValueError):
        TextAugmenter().augment(DEMO_SENTENCE, n=2,
                                keep_words={"quantum"})


def test_augment_rejects_bad_n():
    with pytest.raises(ValueError):
        TextAugmenter().augment(DEMO_SENTENCE, n=0)


def test_augment_rejects_empty_text():
    with pytest.raises(ValueError):
        TextAugmenter().augment("   !!!   ", n=2)
