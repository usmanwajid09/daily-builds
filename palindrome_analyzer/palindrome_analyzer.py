"""Palindrome analysis: check, longest palindromic substring, insertions.

Text is normalised to lowercase alphanumerics first, so case, spaces,
and punctuation never matter ("A man, a plan, a canal: Panama" counts).
Accented letters are kept distinct from their unaccented forms.
"""

MAX_DP_LENGTH = 200


def normalize(text):
    """Lowercase alphanumeric form of ``text``; raises if nothing remains."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    cleaned = "".join(c for c in text.lower() if c.isalnum())
    if not cleaned:
        raise ValueError(f"text must contain a letter or digit, got {text!r}")
    return cleaned


def is_palindrome(text):
    """True if the normalised text reads the same backwards."""
    cleaned = normalize(text)
    return cleaned == cleaned[::-1]


def longest_palindromic_substring(text):
    """Longest palindromic substring of the normalised text.

    Expand-around-center, O(n^2) worst case; ties go to the earliest
    occurrence.  The result is in normalised (lowercase) form.
    """
    s = normalize(text)
    best_start, best_len = 0, 1

    def expand(left, right):
        nonlocal best_start, best_len
        while left >= 0 and right < len(s) and s[left] == s[right]:
            if right - left + 1 > best_len:
                best_start, best_len = left, right - left + 1
            left, right = left - 1, right + 1

    for center in range(len(s)):
        expand(center, center)       # odd length
        expand(center, center + 1)   # even length
    return s[best_start:best_start + best_len]


def count_palindromic_substrings(text):
    """Number of palindromic substrings (by occurrence) in normalised text."""
    s = normalize(text)
    total = 0
    for center in range(len(s)):
        for left, right in ((center, center), (center, center + 1)):
            while left >= 0 and right < len(s) and s[left] == s[right]:
                total += 1
                left, right = left - 1, right + 1
    return total


def min_insertions(text):
    """Minimum characters to insert (anywhere) to make a palindrome.

    Interval DP, O(n^2) time and space, so normalised length is capped
    at ``MAX_DP_LENGTH`` -- this is meant for short strings.
    """
    s = normalize(text)
    n = len(s)
    if n > MAX_DP_LENGTH:
        raise ValueError(
            f"min_insertions supports at most {MAX_DP_LENGTH} normalised "
            f"characters, got {n}")
    # dp[i][j] = min insertions for s[i:j+1]
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            if s[i] == s[j]:
                dp[i][j] = dp[i + 1][j - 1] if length > 2 else 0
            else:
                dp[i][j] = 1 + min(dp[i + 1][j], dp[i][j - 1])
    return dp[0][n - 1]


def analyze(text):
    """Bundle: normalised form, palindrome flag, longest, insertions."""
    cleaned = normalize(text)
    longest = longest_palindromic_substring(text)
    return {
        "normalized": cleaned,
        "length": len(cleaned),
        "is_palindrome": cleaned == cleaned[::-1],
        "longest_palindromic_substring": longest,
        "longest_length": len(longest),
        "palindromic_substring_count": count_palindromic_substrings(text),
        "min_insertions": min_insertions(text) if len(cleaned) <= MAX_DP_LENGTH else None,
    }
