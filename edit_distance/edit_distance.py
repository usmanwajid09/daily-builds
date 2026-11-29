"""Edit-distance utilities: Levenshtein distance, Damerau-Levenshtein
distance (optimal string alignment), normalized similarity, and fuzzy
best-match search over a word list. Standard library only.
"""

__all__ = [
    "levenshtein",
    "damerau_levenshtein",
    "normalized_similarity",
    "best_match",
    "distance_matrix",
]


def _check_str(value, name):
    if not isinstance(value, str):
        raise TypeError("%s must be a str, got %r" % (name, type(value).__name__))


def levenshtein(a, b):
    """Levenshtein distance: minimum insertions, deletions and
    substitutions to turn ``a`` into ``b``. Empty strings are allowed
    (distance is the length of the other string)."""
    _check_str(a, "a")
    _check_str(b, "b")
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Keep the shorter string as the column dimension.
    if len(a) > len(b):
        a, b = b, a
    previous = list(range(len(a) + 1))
    for j, ch_b in enumerate(b, start=1):
        current = [j]
        for i, ch_a in enumerate(a, start=1):
            cost = 0 if ch_a == ch_b else 1
            current.append(
                min(
                    previous[i] + 1,      # deletion
                    current[i - 1] + 1,   # insertion
                    previous[i - 1] + cost,  # substitution
                )
            )
        previous = current
    return previous[-1]


def damerau_levenshtein(a, b):
    """True Damerau-Levenshtein distance (Lowrance-Wagner algorithm):
    Levenshtein plus adjacent transpositions costing 1, with no
    restriction on editing the same substring twice. So "ca" -> "abc"
    costs 2 (one transposition + one insertion) instead of 3, and
    "ab" -> "ba" costs 1 instead of 2."""
    _check_str(a, "a")
    _check_str(b, "b")
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    len_a, len_b = len(a), len(b)
    max_dist = len_a + len_b
    # d has a one-cell border holding max_dist as a sentinel.
    d = [[0] * (len_b + 2) for _ in range(len_a + 2)]
    d[0][0] = max_dist
    for i in range(len_a + 1):
        d[i + 1][0] = max_dist
        d[i + 1][1] = i
    for j in range(len_b + 1):
        d[0][j + 1] = max_dist
        d[1][j + 1] = j
    da = {}  # last row where each character of b was seen in a
    for i in range(1, len_a + 1):
        db = 0  # last column where a[i-1] matched in b
        for j in range(1, len_b + 1):
            i1 = da.get(b[j - 1], 0)
            j1 = db
            if a[i - 1] == b[j - 1]:
                cost = 0
                db = j
            else:
                cost = 1
            d[i + 1][j + 1] = min(
                d[i][j] + cost,      # substitution
                d[i + 1][j] + 1,     # insertion
                d[i][j + 1] + 1,     # deletion
                d[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1),  # transposition
            )
        da[a[i - 1]] = i
    return d[len_a + 1][len_b + 1]


def normalized_similarity(a, b, metric="levenshtein"):
    """Similarity in [0, 1]: 1.0 for identical strings, 0.0 for
    maximally different ones. Defined as ``1 - distance / max(len)``.
    Two empty strings are identical, so similarity is 1.0."""
    _check_str(a, "a")
    _check_str(b, "b")
    if metric not in ("levenshtein", "damerau"):
        raise ValueError("metric must be 'levenshtein' or 'damerau', got %r" % metric)
    if not a and not b:
        return 1.0
    dist = (
        levenshtein(a, b) if metric == "levenshtein"
        else damerau_levenshtein(a, b)
    )
    return 1.0 - dist / max(len(a), len(b))


def best_match(query, candidates, metric="levenshtein", limit=5):
    """Rank ``candidates`` by closeness to ``query``.

    Returns a list of ``(candidate, distance, similarity)`` tuples,
    best first, at most ``limit`` entries. Ties break alphabetically
    so results are deterministic.
    """
    _check_str(query, "query")
    if not isinstance(candidates, (list, tuple)):
        raise TypeError("candidates must be a list or tuple of strings")
    if not candidates:
        raise ValueError("candidates must not be empty")
    for c in candidates:
        _check_str(c, "candidate")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive int, got %r" % (limit,))
    if metric not in ("levenshtein", "damerau"):
        raise ValueError("metric must be 'levenshtein' or 'damerau', got %r" % metric)

    scored = []
    for c in candidates:
        dist = (
            levenshtein(query, c) if metric == "levenshtein"
            else damerau_levenshtein(query, c)
        )
        sim = 1.0 - dist / max(len(query), len(c)) if max(len(query), len(c)) else 1.0
        scored.append((c, dist, sim))
    scored.sort(key=lambda item: (item[1], item[0]))
    return scored[:limit]


def distance_matrix(words, metric="levenshtein"):
    """Pairwise distance matrix (list of lists) for ``words``."""
    if not isinstance(words, (list, tuple)):
        raise TypeError("words must be a list or tuple of strings")
    if not words:
        raise ValueError("words must not be empty")
    for w in words:
        _check_str(w, "word")
    if metric not in ("levenshtein", "damerau"):
        raise ValueError("metric must be 'levenshtein' or 'damerau', got %r" % metric)
    fn = levenshtein if metric == "levenshtein" else damerau_levenshtein
    return [[fn(a, b) for b in words] for a in words]
