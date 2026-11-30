"""Soundex phonetic encoding and fuzzy name matching.

Implements the classic American Soundex algorithm: the first letter
is kept, consonants map to digits 1-6, vowels and H/W are dropped
(H and W do not break runs of equal codes), adjacent equal codes
collapse to one, and the result is padded or truncated to 4
characters.  Names that sound alike share a code, which makes it
useful for fuzzy matching of misspelled names.
"""

__all__ = ["encode", "find_matches", "soundex_match"]

_CODES = {
    "b": "1", "f": "1", "p": "1", "v": "1",
    "c": "2", "g": "2", "j": "2", "k": "2",
    "q": "2", "s": "2", "x": "2", "z": "2",
    "d": "3", "t": "3",
    "l": "4",
    "m": "5", "n": "5",
    "r": "6",
}
# Vowels and Y break a run of equal codes; H and W do not.
_SEPARATORS = set("aeiouy")


def _validate_name(name):
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name must not be empty")
    if not cleaned.isalpha():
        raise ValueError(
            f"name must contain only letters: {name!r}"
        )
    return cleaned


def encode(name):
    """Return the 4-character Soundex code for *name*.

    Examples: encode("Robert") == "R163", encode("Smith") == "S530".

    Raises:
        TypeError: if *name* is not a string.
        ValueError: if *name* is empty or contains non-letters.
    """
    cleaned = _validate_name(name)
    lower = cleaned.lower()
    first = lower[0].upper()
    digits = []
    prev_code = _CODES.get(lower[0])  # first letter's code: a following
    # letter with the same code is dropped, as in classic Soundex.
    for char in lower[1:]:
        code = _CODES.get(char)
        if code is None:
            # Vowels/Y reset the run; H/W do not.
            if char in _SEPARATORS:
                prev_code = None
            continue
        if code == prev_code:
            continue
        digits.append(code)
        prev_code = code
    code = first + "".join(digits)
    return (code + "000")[:4]


def soundex_match(name_a, name_b):
    """Return True if *name_a* and *name_b* share a Soundex code."""
    return encode(name_a) == encode(name_b)


def find_matches(query, candidates):
    """Return [(name, code), ...] of candidates sounding like *query*.

    *candidates* must be a non-empty iterable of names; each entry is
    validated the same way as in :func:`encode`.  Matches keep their
    original order; non-matching names are omitted.
    """
    query_code = encode(query)
    if candidates is None:
        raise TypeError("candidates must be an iterable of names")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("candidates must not be empty")
    matches = []
    for candidate in candidates:
        if encode(candidate) == query_code:
            matches.append((candidate, query_code))
    return matches
