"""Jaro and Jaro-Winkler string similarity.

Jaro similarity counts characters matching within a window of
``max(len1, len2) // 2 - 1`` positions, discounted by transpositions
among the matched characters.  Jaro-Winkler adds a prefix boost
``prefix * weight * (1 - jaro)`` (prefix capped at 4, weight 0.1)
applied only when the Jaro score exceeds the boost threshold 0.7 --
the classic record-linkage / fuzzy-name-matching metric.  Comparison
is case-sensitive; two empty strings score 1.0, one empty scores 0.0.
"""

__all__ = ["jaro", "jaro_winkler", "jaro_distance",
           "jaro_winkler_distance", "best_match"]


def _check_strings(a, b):
    for name, value in (("a", a), ("b", b)):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")


def jaro(a, b):
    """Jaro similarity of *a* and *b*, in [0, 1]."""
    _check_strings(a, b)
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(len(a), len(b)) // 2 - 1
    window = max(window, 0)
    b_used = [False] * len(b)
    a_matched = []
    for i, char in enumerate(a):
        lo = max(0, i - window)
        hi = min(len(b), i + window + 1)
        for j in range(lo, hi):
            if not b_used[j] and b[j] == char:
                b_used[j] = True
                a_matched.append(char)
                break
    matches = len(a_matched)
    if matches == 0:
        return 0.0
    b_matched = [b[j] for j in range(len(b)) if b_used[j]]
    transpositions = sum(1 for x, y in zip(a_matched, b_matched)
                         if x != y) // 2
    return (matches / len(a) + matches / len(b)
            + (matches - transpositions) / matches) / 3


def _check_winkler_params(prefix_weight, boost_threshold, max_prefix):
    if isinstance(prefix_weight, bool) or not isinstance(
            prefix_weight, (int, float)):
        raise TypeError("prefix_weight must be a number")
    if not 0.0 <= prefix_weight <= 0.25:
        raise ValueError(
            f"prefix_weight must be between 0 and 0.25, got {prefix_weight}")
    if isinstance(boost_threshold, bool) or not isinstance(
            boost_threshold, (int, float)):
        raise TypeError("boost_threshold must be a number")
    if not 0.0 <= boost_threshold <= 1.0:
        raise ValueError(
            f"boost_threshold must be between 0 and 1, got {boost_threshold}")
    if isinstance(max_prefix, bool) or not isinstance(max_prefix, int):
        raise TypeError("max_prefix must be an integer")
    if max_prefix < 0:
        raise ValueError(f"max_prefix must be at least 0, got {max_prefix}")


def jaro_winkler(a, b, prefix_weight=0.1, boost_threshold=0.7,
                 max_prefix=4):
    """Jaro-Winkler similarity of *a* and *b*, in [0, 1]."""
    _check_winkler_params(prefix_weight, boost_threshold, max_prefix)
    score = jaro(a, b)
    if score <= boost_threshold:
        return score
    prefix = 0
    for char_a, char_b in zip(a, b):
        if char_a != char_b or prefix == max_prefix:
            break
        prefix += 1
    return score + prefix * prefix_weight * (1 - score)


def jaro_distance(a, b):
    """Jaro distance: ``1 - jaro(a, b)``."""
    return 1.0 - jaro(a, b)


def jaro_winkler_distance(a, b, prefix_weight=0.1, boost_threshold=0.7,
                          max_prefix=4):
    """Jaro-Winkler distance: ``1 - jaro_winkler(a, b)``."""
    return 1.0 - jaro_winkler(a, b, prefix_weight, boost_threshold,
                              max_prefix)


def best_match(query, candidates, threshold=0.0):
    """Best Jaro-Winkler match for *query* among *candidates*.

    Returns ``(candidate, score)`` for the highest score (first one
    wins ties), or ``None`` if the best score is below *threshold*.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not query:
        raise ValueError("query must not be empty")
    if isinstance(candidates, str):
        raise TypeError("candidates must be a sequence of strings, "
                        "not a single string")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("candidates must not be empty")
    for cand in candidates:
        if not isinstance(cand, str):
            raise TypeError("every candidate must be a string")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be a number")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    best = max(candidates, key=lambda cand: jaro_winkler(query, cand))
    score = jaro_winkler(query, best)
    if score < threshold:
        return None
    return best, score
