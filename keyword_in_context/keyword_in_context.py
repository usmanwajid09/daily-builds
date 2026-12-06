"""Keyword in context (KWIC) concordance.

Finds every occurrence of a keyword in a corpus and prints the words
around it, so you can see how a word is actually used.  Supports
case-insensitive matching (the default) and regular-expression matching.
"""

import re
from dataclasses import dataclass, field


@dataclass
class ConcordanceLine:
    """One occurrence of the keyword, with its surrounding context."""

    left: list
    keyword: str
    right: list
    line_no: int
    position: int

    def __str__(self):
        left = " ".join(self.left)
        right = " ".join(self.right)
        return f"{left} [{self.keyword}] {right}".strip()

    def as_dict(self):
        return {
            "left": list(self.left),
            "keyword": self.keyword,
            "right": list(self.right),
            "line_no": self.line_no,
            "position": self.position,
        }


def _split_lines(corpus):
    """Accept a multi-line string or a list of lines; return a list of lines."""
    if isinstance(corpus, str):
        if not corpus.strip():
            raise ValueError("corpus must not be empty")
        return corpus.splitlines()
    if isinstance(corpus, (list, tuple)):
        if not corpus:
            raise ValueError("corpus must not be empty")
        lines = []
        for item in corpus:
            if not isinstance(item, str):
                raise TypeError("every line of the corpus must be a string")
            lines.append(item)
        return lines
    raise TypeError("corpus must be a string or a list of strings")


def _compile_pattern(keyword, case_sensitive, regex):
    if not isinstance(keyword, str) or not keyword:
        raise ValueError("keyword must be a non-empty string")
    if regex:
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            return re.compile(keyword, flags)
        except re.error as exc:
            raise ValueError(f"invalid regular expression {keyword!r}: {exc}") from exc
    return None


def find_keyword(keyword, corpus, window=5, case_sensitive=False, regex=False):
    """Find every occurrence of ``keyword`` in ``corpus``.

    Args:
        keyword: the word to look for, or a regex pattern when ``regex`` is
            True.
        corpus: a multi-line string or a list of lines (strings).
        window: how many words of context to keep on each side (>= 0).
        case_sensitive: when False (default) matching ignores case.
        regex: when True, ``keyword`` is treated as a regular expression
            and any token it matches counts as a hit.

    Returns:
        A list of :class:`ConcordanceLine`, in corpus order.  Empty when
        the keyword never occurs.
    """
    if not isinstance(window, int) or isinstance(window, bool):
        raise TypeError("window must be an integer")
    if window < 0:
        raise ValueError("window must be >= 0")
    pattern = _compile_pattern(keyword, case_sensitive, regex)
    lines = _split_lines(corpus)
    needle = keyword if case_sensitive else keyword.lower()
    results = []
    for line_no, line in enumerate(lines, start=1):
        tokens = line.split()
        for pos, token in enumerate(tokens):
            if regex:
                matched = pattern.search(token) is not None
                shown = token
            else:
                hay = token if case_sensitive else token.lower()
                matched = hay == needle
                shown = token
            if not matched:
                continue
            left = tokens[max(0, pos - window):pos]
            right = tokens[pos + 1:pos + 1 + window]
            results.append(
                ConcordanceLine(
                    left=left,
                    keyword=shown,
                    right=right,
                    line_no=line_no,
                    position=pos,
                )
            )
    return results


def format_line(line, width=None):
    """Render one concordance line as ``left [KEYWORD] right``.

    When ``width`` is given, the left context is right-aligned to
    ``width`` characters so the keywords line up in a column.
    """
    text = str(line)
    if width is None:
        return text
    left = " ".join(line.left)
    return f"{left:>{width}} [{line.keyword}] {' '.join(line.right)}".rstrip()


class Concordance:
    """A KWIC concordance over a fixed corpus.

    Build once, then search many keywords without re-splitting the text.
    """

    def __init__(self, corpus):
        self.lines = _split_lines(corpus)
        self.corpus = "\n".join(self.lines)

    def search(self, keyword, window=5, case_sensitive=False, regex=False):
        """Find ``keyword`` in this concordance (see :func:`find_keyword`)."""
        return find_keyword(
            keyword,
            self.lines,
            window=window,
            case_sensitive=case_sensitive,
            regex=regex,
        )

    def concordance(self, keyword, window=5, case_sensitive=False, regex=False):
        """Return the matches as aligned ``left [KEYWORD] right`` strings."""
        matches = self.search(keyword, window, case_sensitive, regex)
        if not matches:
            return []
        width = max(len(" ".join(m.left)) for m in matches)
        return [format_line(m, width=width) for m in matches]

    def __len__(self):
        return len(self.lines)
