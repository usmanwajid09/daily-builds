"""Burrows-Wheeler transform (BWT) and its inverse.

The BWT appends a sentinel character that occurs nowhere in the text,
sorts all rotations of the result, and emits the last column of that
matrix.  Equal characters tend to cluster into runs, which is why
bzip2 runs the BWT before move-to-front + Huffman coding.  The
transform is exactly invertible from the last column alone via the
LF-mapping.
"""


def _validate_sentinel(sentinel):
    if not isinstance(sentinel, str) or len(sentinel) != 1:
        raise ValueError(f"sentinel must be a single character, got {sentinel!r}")
    return sentinel


def _validate_text(text, sentinel, name="text"):
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string, got {type(text).__name__}")
    if not text:
        raise ValueError(f"{name} must not be empty")
    if sentinel in text:
        raise ValueError(f"{name} must not contain the sentinel {sentinel!r}")
    return text


def rotations(text, sentinel="$"):
    """Sorted rotations of ``text + sentinel`` (the BWT matrix rows)."""
    _validate_sentinel(sentinel)
    _validate_text(text, sentinel)
    s = text + sentinel
    return sorted(s[i:] + s[:i] for i in range(len(s)))


def bwt(text, sentinel="$"):
    """Burrows-Wheeler transform of ``text`` (sentinel included).

    >>> bwt("banana")
    'annb$aa'
    """
    return "".join(row[-1] for row in rotations(text, sentinel))


def inverse_bwt(transformed, sentinel="$"):
    """Recover the original text from its BWT (sentinel removed).

    Rebuilds the rotation matrix column by column: sorting the last
    column gives the first column, and repeatedly prepending the last
    column and re-sorting reconstructs every row; the row ending in
    the sentinel is the original text plus sentinel.
    """
    _validate_sentinel(sentinel)
    if not isinstance(transformed, str):
        raise ValueError(
            f"transformed must be a string, got {type(transformed).__name__}")
    if not transformed:
        raise ValueError("transformed must not be empty")
    if transformed.count(sentinel) != 1:
        raise ValueError(
            f"transformed must contain exactly one sentinel {sentinel!r}, "
            f"got {transformed.count(sentinel)}")
    rows = [""] * len(transformed)
    for _ in range(len(transformed)):
        rows = sorted(transformed[i] + rows[i] for i in range(len(transformed)))
    for row in rows:
        if row.endswith(sentinel):
            return row[:-1]
    raise ValueError("transformed is not a valid Burrows-Wheeler transform")


def count_runs(text):
    """Number of maximal runs of one repeated character in ``text``."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not text:
        raise ValueError("text must not be empty")
    return 1 + sum(a != b for a, b in zip(text, text[1:]))


def analyze(text, sentinel="$"):
    """BWT of ``text`` plus how much it clusters characters into runs."""
    transformed = bwt(text, sentinel)
    return {
        "original": text,
        "transformed": transformed,
        "round_trip_ok": inverse_bwt(transformed, sentinel) == text,
        "runs_before": count_runs(text),
        "runs_after": count_runs(transformed),
    }
