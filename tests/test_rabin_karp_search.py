import pytest
from rabin_karp_search.rabin_karp_search import (
    RabinKarpSearcher, multi_pattern_search, rabin_karp_search, search_with_stats)


def test_basic():
    assert rabin_karp_search("hello world", "world") == [6]

def test_overlapping():
    assert rabin_karp_search("aaaa", "aa") == [0, 1, 2]

def test_no_match():
    assert rabin_karp_search("abcdef", "gh") == []

def test_pattern_longer_than_text():
    assert rabin_karp_search("ab", "abc") == []

def test_whole_text():
    assert rabin_karp_search("exact", "exact") == [0]

def test_empty_text():
    assert rabin_karp_search("", "a") == []

def test_multiple():
    assert rabin_karp_search("the cat, the dog", "the") == [0, 9]

def test_stats_no_spurious_with_large_mod():
    r = search_with_stats("abcabc", "abc")
    assert r.occurrences == [0, 3] and r.spurious_hits == 0 and r.hash_hits == 2

def test_spurious_hits_counted_with_tiny_mod():
    # mod=2 forces hash collisions; verification must keep results exact.
    text, pattern = "ababa", "aa"
    r = search_with_stats(text, pattern, base=2, mod=2)
    assert r.occurrences == []
    assert r.spurious_hits == r.hash_hits

def test_matches_naive_on_randomish_text():
    text = "".join(chr(97 + (i * 7) % 5) for i in range(200))
    pattern = text[50:55]
    expected = [i for i in range(len(text) - 4) if text[i:i + 5] == pattern]
    assert rabin_karp_search(text, pattern) == expected

def test_multi_pattern():
    assert multi_pattern_search("fox and dog", ["fox", "dog", "cat"]) == {
        "fox": [0], "dog": [8], "cat": []}

def test_class_wrapper():
    s = RabinKarpSearcher()
    assert s.search("abcabc", "bc") == [1, 4]
    assert s.search_with_stats("abc", "d").occurrences == []

def test_invalid_inputs():
    with pytest.raises(ValueError):
        rabin_karp_search("abc", "")
    with pytest.raises(ValueError):
        rabin_karp_search(123, "a")
    with pytest.raises(ValueError):
        rabin_karp_search("abc", "a", base=1)
    with pytest.raises(ValueError):
        rabin_karp_search("abc", "a", mod=1)
    with pytest.raises(ValueError):
        multi_pattern_search("abc", [])
