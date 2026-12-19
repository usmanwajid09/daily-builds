"""Suffix array construction, pattern search, and LCP array.

The suffix array of a text is the list of starting positions of its
suffixes, sorted lexicographically.  It supports substring search by
binary search in O(m log n) and, together with the LCP (longest common
prefix) array computed by Kasai's algorithm, answers questions such
as the longest repeated substring.
"""


def _validate_text(text, name="text"):
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string, got {type(text).__name__}")
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


def _validate_sa(text, sa):
    if isinstance(sa, (str, bytes)) or not isinstance(sa, (list, tuple)):
        raise ValueError("sa must be a list or tuple of integers")
    if sorted(sa) != list(range(len(text))):
        raise ValueError(
            f"sa must be a permutation of range({len(text)}), got {list(sa)!r}")
    return list(sa)


def build_suffix_array(text):
    """Suffix array of ``text`` via the O(n log^2 n) doubling algorithm.

    >>> build_suffix_array("banana")
    [5, 3, 1, 0, 4, 2]
    """
    _validate_text(text)
    n = len(text)
    sa = list(range(n))
    rank = [ord(c) for c in text]
    k = 1
    while True:
        sa.sort(key=lambda i: (rank[i], rank[i + k] if i + k < n else -1))
        new_rank = [0] * n
        for prev, cur in zip(sa, sa[1:]):
            prev_key = (rank[prev], rank[prev + k] if prev + k < n else -1)
            cur_key = (rank[cur], rank[cur + k] if cur + k < n else -1)
            new_rank[cur] = new_rank[prev] + (cur_key > prev_key)
        rank = new_rank
        if rank[sa[-1]] == n - 1:
            return sa
        k *= 2


def suffixes(text, sa=None):
    """The suffixes of ``text`` in sorted (suffix-array) order."""
    _validate_text(text)
    sa = build_suffix_array(text) if sa is None else _validate_sa(text, sa)
    return [text[i:] for i in sa]


def lcp_array(text, sa=None):
    """LCP array by Kasai's algorithm.

    ``lcp[i]`` is the length of the longest common prefix of the
    suffixes at ranks ``i`` and ``i - 1``; ``lcp[0]`` is always 0.
    """
    _validate_text(text)
    sa = build_suffix_array(text) if sa is None else _validate_sa(text, sa)
    n = len(text)
    rank = [0] * n
    for r, pos in enumerate(sa):
        rank[pos] = r
    lcp = [0] * n
    h = 0
    for i in range(n):
        r = rank[i]
        if r == 0:
            continue
        j = sa[r - 1]
        while i + h < n and j + h < n and text[i + h] == text[j + h]:
            h += 1
        lcp[r] = h
        if h:
            h -= 1
    return lcp


def search(text, pattern, sa=None):
    """Sorted starting positions of every occurrence of ``pattern``.

    Binary search over the suffix array for the range of suffixes
    having ``pattern`` as a prefix; overlapping matches are included.
    Returns ``[]`` when the pattern does not occur.
    """
    _validate_text(text)
    _validate_text(pattern, "pattern")
    sa = build_suffix_array(text) if sa is None else _validate_sa(text, sa)
    n, m = len(text), len(pattern)
    if m > n:
        return []

    def bound(want_first):
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = text[sa[mid]:sa[mid] + m]
            if prefix < pattern or (not want_first and prefix == pattern):
                lo = mid + 1
            else:
                hi = mid
        return lo

    first, last = bound(True), bound(False)
    return sorted(sa[first:last])


def count_occurrences(text, pattern, sa=None):
    """Number of (possibly overlapping) occurrences of ``pattern``."""
    return len(search(text, pattern, sa))


def longest_repeated_substring(text):
    """``(substring, positions)`` for the longest substring occurring twice+.

    Ties go to the lexicographically smallest substring.  Returns
    ``("", [])`` when no character repeats.
    """
    _validate_text(text)
    sa = build_suffix_array(text)
    lcp = lcp_array(text, sa)
    best_len = max(lcp, default=0)
    if best_len == 0:
        return "", []
    rank = lcp.index(best_len)
    substring = text[sa[rank]:sa[rank] + best_len]
    return substring, search(text, substring, sa)
