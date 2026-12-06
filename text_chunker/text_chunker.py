"""Noun-phrase chunker over POS-tagged text.

A chunker groups a flat sequence of (word, tag) pairs into phrases --
here noun phrases such as "the quick brown fox" -- using a small
regex-style grammar over the tags.  A grammar rule is a label plus a
pattern like ``DT? JJ* NN+``: each element is a tag name (matched by
prefix, so ``NN`` also matches ``NNS`` and ``NNP`` -- or a full regex
such as ``NN.*``) with the quantifiers ``?`` (0 or 1), ``*`` (0 or
more) and ``+`` (1 or more).  The default grammar finds simple noun
phrases; pass your own grammar to chunk other phrase types.

Input is pre-tagged text (a list of (word, tag) pairs, or a string of
``word/TAG`` tokens).  A tiny built-in heuristic tagger
(:func:`simple_tag`) is included so raw text can be chunked too, but
its tags are rough -- for serious use, tag with a real tagger first.
"""

import re

DEFAULT_GRAMMAR = {
    "NP": "DT? JJ* NN+",
}

# Small lexicon for the built-in heuristic tagger.
_DETERMINERS = {
    "the", "a", "an", "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their",
    "some", "any", "no", "every", "each", "all",
}
_PREPOSITIONS = {
    "in", "on", "at", "by", "with", "for", "of", "to", "from",
    "over", "under", "near", "after", "before", "between",
}
_PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them", "who", "what",
}
_COMMON_VERBS = {
    "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might",
    "jumps", "runs", "sits", "sleeps", "eats", "reads", "writes",
    "loves", "likes", "hates", "chases", "catches", "sees", "hears",
}
_ADVERBS = {"quickly", "slowly", "very", "really", "just", "now", "then", "here", "there"}


def simple_tag(tokens):
    """Rough heuristic POS tagging for raw word tokens.

    Determiners, prepositions, pronouns and a small verb list are
    recognised by lookup; -ly words become adverbs, -ing / -ed words
    become verbs, and everything else defaults to a noun.  Good enough
    for a demo -- use a real tagger for real text.
    """
    if not isinstance(tokens, (list, tuple)):
        raise TypeError("tokens must be a list of strings")
    tagged = []
    for token in tokens:
        if not isinstance(token, str) or not token:
            raise ValueError("every token must be a non-empty string")
        word = token.lower()
        if word in _DETERMINERS:
            tag = "DT"
        elif word in _PREPOSITIONS:
            tag = "IN"
        elif word in _PRONOUNS:
            tag = "PRP"
        elif word in _COMMON_VERBS:
            tag = "VBZ"
        elif word in _ADVERBS or word.endswith("ly"):
            tag = "RB"
        elif word.endswith("ing"):
            tag = "VBG"
        elif word.endswith("ed"):
            tag = "VBD"
        elif word.endswith("s") and not word.endswith("ss"):
            tag = "NNS"
        elif word[0].isupper():
            tag = "NNP"
        else:
            tag = "NN"
        tagged.append((token, tag))
    return tagged


def parse_tagged_text(text):
    """Parse a ``"word/TAG word/TAG ..."`` string into (word, tag) pairs."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    tagged = []
    for token in text.split():
        if "/" not in token:
            raise ValueError(
                f"token {token!r} is not in word/TAG form "
                "(expected e.g. 'fox/NN')"
            )
        word, tag = token.rsplit("/", 1)
        if not word or not tag:
            raise ValueError(f"token {token!r} is not in word/TAG form")
        tagged.append((word, tag))
    return tagged


def _parse_pattern(pattern):
    """Parse ``"DT? JJ* NN+"`` into [(tag_regex, min, max), ...].

    Each element is a tag name plus an optional quantifier ``?`` (0 or
    1), ``*`` (0 or more) or ``+`` (1 or more).  A plain tag name
    matches by prefix, so ``NN`` also matches ``NNS`` and ``NNP``.
    An element containing regex metacharacters (e.g. ``NN.*``) is used
    as a full regex instead.
    """
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("grammar pattern must be a non-empty string")
    elements = []
    for piece in pattern.split():
        quantifier = None
        # A trailing ?, * or + is a quantifier only when it follows a
        # plain tag character -- "NN+" means tag NN, one or more,
        # while "JJ.*" is a regex with no quantifier.
        if piece and piece[-1] in "?*+" and len(piece) > 1 and piece[-2].isalnum():
            quantifier = piece[-1]
            piece = piece[:-1]
        if not piece:
            raise ValueError(f"invalid grammar element in pattern {pattern!r}")
        if re.fullmatch(r"[A-Za-z]+", piece):
            regex = re.compile("^" + re.escape(piece))
        else:
            try:
                regex = re.compile(f"^(?:{piece})$")
            except re.error as exc:
                raise ValueError(f"invalid tag regex {piece!r}: {exc}") from exc
        lo, hi = {"?": (0, 1), "*": (0, None), "+": (1, None)}.get(
            quantifier, (1, 1)
        )
        elements.append((regex, lo, hi))
    return elements


def _match_at(elements, tags, start):
    """Greedy match of a parsed pattern at position ``start``.

    Returns the end index (exclusive) of the longest match, or None
    when the pattern cannot match at all.
    """
    def rec(elem_idx, pos):
        if elem_idx == len(elements):
            return pos
        regex, lo, hi = elements[elem_idx]
        # Count how many consecutive tags match this element.
        count = 0
        while pos + count < len(tags) and regex.match(tags[pos + count]):
            count += 1
        # Try the longest run first, then back off (greedy with backtracking).
        upper = count if hi is None else min(count, hi)
        for take in range(upper, lo - 1, -1):
            end = rec(elem_idx + 1, pos + take)
            if end is not None:
                return end
        return None

    end = rec(0, start)
    if end is None or end == start:
        return None
    return end


class Chunk:
    """One phrase found by the chunker: label, span and tokens."""

    def __init__(self, label, start, end, tokens):
        self.label = label
        self.start = start
        self.end = end
        self.tokens = list(tokens)

    @property
    def words(self):
        return [word for word, _ in self.tokens]

    @property
    def text(self):
        return " ".join(self.words)

    def __repr__(self):
        return f"Chunk({self.label!r}, {self.start}:{self.end}, {self.text!r})"

    def __eq__(self, other):
        return (
            isinstance(other, Chunk)
            and self.label == other.label
            and self.start == other.start
            and self.end == other.end
            and self.tokens == other.tokens
        )


class TextChunker:
    """Regex-grammar chunker over POS-tagged tokens."""

    def __init__(self, grammar=None):
        grammar = dict(DEFAULT_GRAMMAR) if grammar is None else dict(grammar)
        if not grammar:
            raise ValueError("grammar must not be empty")
        self.grammar = grammar
        self._parsed = {}
        for label, pattern in grammar.items():
            if not isinstance(label, str) or not label:
                raise ValueError("grammar labels must be non-empty strings")
            self._parsed[label] = _parse_pattern(pattern)

    def chunk(self, tagged):
        """Chunk a list of (word, tag) pairs; returns a list of Chunk.

        Chunks never overlap: scanning left to right, the first grammar
        rule that matches at a position wins, and the scan continues
        after the chunk.
        """
        tagged = self._validate(tagged)
        tags = [tag for _, tag in tagged]
        chunks = []
        i = 0
        while i < len(tagged):
            matched = False
            for label, elements in self._parsed.items():
                end = _match_at(elements, tags, i)
                if end is not None:
                    chunks.append(Chunk(label, i, end, tagged[i:end]))
                    i = end
                    matched = True
                    break
            if not matched:
                i += 1
        return chunks

    def chunk_text(self, text):
        """Chunk a ``"word/TAG ..."`` string; returns a list of Chunk."""
        return self.chunk(parse_tagged_text(text))

    def to_tree(self, tagged, chunks=None):
        """Render tagged tokens as a bracketed tree string.

        Chunked spans become ``(LABEL word/TAG ...)``; tokens outside
        any chunk stay flat.
        """
        tagged = self._validate(tagged)
        if chunks is None:
            chunks = self.chunk(tagged)
        by_start = {c.start: c for c in chunks}
        parts = []
        i = 0
        while i < len(tagged):
            chunk = by_start.get(i)
            if chunk is not None:
                inner = " ".join(f"{w}/{t}" for w, t in chunk.tokens)
                parts.append(f"({chunk.label} {inner})")
                i = chunk.end
            else:
                word, tag = tagged[i]
                parts.append(f"{word}/{tag}")
                i += 1
        return "(S " + " ".join(parts) + ")"

    @staticmethod
    def _validate(tagged):
        if not isinstance(tagged, (list, tuple)) or not tagged:
            raise ValueError("tagged input must be a non-empty list of (word, tag) pairs")
        pairs = []
        for pair in tagged:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"each item must be a (word, tag) pair, got {pair!r}")
            word, tag = pair
            if not isinstance(word, str) or not word:
                raise ValueError(f"word must be a non-empty string, got {word!r}")
            if not isinstance(tag, str) or not tag:
                raise ValueError(f"tag must be a non-empty string, got {tag!r}")
            pairs.append((word, tag))
        return pairs


def chunk(tagged, grammar=None):
    """Convenience wrapper: chunk (word, tag) pairs with the default grammar."""
    return TextChunker(grammar).chunk(tagged)


def chunk_text(text, grammar=None):
    """Convenience wrapper: chunk a ``"word/TAG ..."`` string."""
    return TextChunker(grammar).chunk_text(text)
