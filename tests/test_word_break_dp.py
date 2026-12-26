import pytest
from word_break_dp import can_break, count_segmentations, all_segmentations, min_word_segmentation

WORDS = {"cat", "cats", "and", "sand", "dog", "leet", "code"}

def test_leetcode():
    assert can_break("leetcode", WORDS) is True

def test_impossible():
    assert can_break("catsandog", WORDS) is False
    assert count_segmentations("catsandog", WORDS) == 0
    assert min_word_segmentation("catsandog", WORDS) is None
    assert all_segmentations("catsandog", WORDS) == []

def test_catsanddog_count():
    assert count_segmentations("catsanddog", WORDS) == 2

def test_all_segmentations_content():
    segs = {tuple(s) for s in all_segmentations("catsanddog", WORDS)}
    assert segs == {("cat", "sand", "dog"), ("cats", "and", "dog")}

def test_min_word_segmentation():
    seg = min_word_segmentation("catsanddog", WORDS)
    assert len(seg) == 3 and "".join(seg) == "catsanddog"

def test_min_prefers_long_word():
    assert min_word_segmentation("aaaa", {"a", "aa", "aaaa"}) == ["aaaa"]

def test_empty_string():
    assert can_break("", WORDS) is True
    assert count_segmentations("", WORDS) == 1
    assert all_segmentations("", WORDS) == [[]]
    assert min_word_segmentation("", WORDS) == []

def test_empty_dictionary():
    assert can_break("cat", set()) is False
    assert count_segmentations("cat", []) == 0

def test_repeated_word_count():
    # "aaa" with {a, aa}: a+a+a, a+aa, aa+a
    assert count_segmentations("aaa", {"a", "aa"}) == 3

def test_limit_respected():
    segs = all_segmentations("a" * 10, {"a", "aa"}, limit=5)
    assert len(segs) == 5
    assert all("".join(s) == "a" * 10 for s in segs)

def test_words_as_list():
    assert can_break("leetcode", ["leet", "code"]) is True

def test_non_string_s_rejected():
    with pytest.raises(ValueError):
        can_break(123, WORDS)

def test_empty_word_rejected():
    with pytest.raises(ValueError):
        can_break("cat", {"cat", ""})

def test_string_dictionary_rejected():
    with pytest.raises(ValueError):
        can_break("cat", "cat")

def test_bad_limit_rejected():
    with pytest.raises(ValueError):
        all_segmentations("cat", WORDS, limit=0)
