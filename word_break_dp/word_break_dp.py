"""Word break by dynamic programming.

Given a string and a dictionary, decide whether the string can be
segmented into dictionary words, count the segmentations, enumerate
them (bounded), and find a segmentation with the fewest words.
DP over prefixes: dp[i] concerns s[:i]; only substrings up to the
longest dictionary word are checked, so it runs in O(n * L).
"""

def _validate(s, words):
    if not isinstance(s, str):
        raise ValueError("s must be a string")
    if isinstance(words, (str, bytes)) or words is None:
        raise ValueError("words must be an iterable of strings")
    try:
        word_set = set(words)
    except TypeError:
        raise ValueError("words must be an iterable of strings")
    for w in word_set:
        if not isinstance(w, str) or w == "":
            raise ValueError("every dictionary word must be a non-empty string")
    return s, word_set

def _dp(s, word_set):
    """counts[i] = segmentations of s[:i]; prev[i] = start indices j
    such that s[j:i] is a word and s[:j] is segmentable."""
    n = len(s)
    max_len = max((len(w) for w in word_set), default=0)
    counts = [0] * (n + 1)
    counts[0] = 1
    prev = [[] for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            if counts[j] and s[j:i] in word_set:
                counts[i] += counts[j]
                prev[i].append(j)
    return counts, prev

def can_break(s, words):
    """True if s can be fully segmented into dictionary words."""
    s, word_set = _validate(s, words)
    if s == "":
        return True
    counts, _ = _dp(s, word_set)
    return counts[len(s)] > 0

def count_segmentations(s, words):
    """Number of distinct segmentations of s (0 if impossible)."""
    s, word_set = _validate(s, words)
    counts, _ = _dp(s, word_set)
    return counts[len(s)]

def all_segmentations(s, words, limit=100):
    """Up to `limit` segmentations, each a list of words."""
    s, word_set = _validate(s, words)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if s == "":
        return [[]]
    counts, prev = _dp(s, word_set)
    if counts[len(s)] == 0:
        return []
    results = []
    def backtrack(i, suffix):
        if len(results) >= limit:
            return
        if i == 0:
            results.append(list(reversed(suffix)))
            return
        for j in prev[i]:
            suffix.append(s[j:i])
            backtrack(j, suffix)
            suffix.pop()
            if len(results) >= limit:
                return
    backtrack(len(s), [])
    return results

def min_word_segmentation(s, words):
    """Segmentation with the fewest words, or None if impossible."""
    s, word_set = _validate(s, words)
    if s == "":
        return []
    n = len(s)
    max_len = max((len(w) for w in word_set), default=0)
    INF = float("inf")
    best = [INF] * (n + 1)
    best[0] = 0
    choice = [-1] * (n + 1)
    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            if best[j] + 1 < best[i] and s[j:i] in word_set:
                best[i] = best[j] + 1
                choice[i] = j
    if best[n] == INF:
        return None
    out, i = [], n
    while i > 0:
        j = choice[i]
        out.append(s[j:i])
        i = j
    return list(reversed(out))
