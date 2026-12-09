"""SimHash fingerprints and near-duplicate detection.

Each token is hashed (SHA-1, first ``bits`` bits); per-bit votes are
weighted by token frequency and the sign of each column gives the
fingerprint.  Similar documents differ in few bits, so Hamming
distance is a cheap near-duplicate test.
"""

import hashlib
import re
from collections import Counter

__all__ = ["tokenize", "simhash", "hamming_distance", "similarity",
           "DuplicateDetector"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _check_bits(bits):
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise TypeError("bits must be an integer")
    if not 8 <= bits <= 128:
        raise ValueError("bits must be between 8 and 128")
    return bits


def tokenize(text):
    """Lower-case alphanumeric tokens of *text* (must be non-empty)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no tokens")
    return tokens


def _token_hash(token, bits):
    digest = hashlib.sha1(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big") >> (128 - bits)


def simhash(text, bits=64):
    """Return the ``bits``-wide SimHash fingerprint of *text* as an int.

    *text* may be a string or an iterable of token strings.
    """
    _check_bits(bits)
    if isinstance(text, str):
        tokens = tokenize(text)
    else:
        try:
            tokens = [str(t).lower() for t in text]
        except TypeError:
            raise TypeError("text must be a string or iterable of tokens") from None
        if not tokens or any(not t for t in tokens):
            raise ValueError("tokens must be non-empty strings")
    votes = [0] * bits
    for token, weight in Counter(tokens).items():
        h = _token_hash(token, bits)
        for i in range(bits):
            votes[i] += weight if (h >> i) & 1 else -weight
    fingerprint = 0
    for i, vote in enumerate(votes):
        if vote > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming_distance(a, b, bits=64):
    """Number of differing bits between fingerprints *a* and *b*."""
    _check_bits(bits)
    for value in (a, b):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("fingerprints must be integers")
        if not 0 <= value < (1 << bits):
            raise ValueError(f"fingerprint out of range for {bits} bits")
    return bin(a ^ b).count("1")


def similarity(a, b, bits=64):
    """1.0 for identical fingerprints, 0.0 for opposite ones."""
    return 1.0 - hamming_distance(a, b, bits) / bits


class DuplicateDetector:
    """Index documents by SimHash and find near-duplicates."""

    def __init__(self, documents=None, bits=64, max_distance=3):
        self.bits = _check_bits(bits)
        if isinstance(max_distance, bool) or not isinstance(max_distance, int):
            raise TypeError("max_distance must be an integer")
        if not 0 <= max_distance <= bits:
            raise ValueError("max_distance must be between 0 and bits")
        self.max_distance = max_distance
        self.fingerprints = {}
        if documents:
            for doc_id, text in documents:
                self.add(doc_id, text)

    def add(self, doc_id, text):
        """Add (or replace) a document; returns its fingerprint."""
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("doc_id must be a non-empty string")
        fp = simhash(text, self.bits)
        self.fingerprints[doc_id] = fp
        return fp

    def __len__(self):
        return len(self.fingerprints)

    def query(self, text, max_distance=None):
        """[(doc_id, distance)] within threshold, closest first."""
        limit = self.max_distance if max_distance is None else max_distance
        if not isinstance(limit, int) or not 0 <= limit <= self.bits:
            raise ValueError("max_distance must be between 0 and bits")
        fp = simhash(text, self.bits)
        hits = [(doc_id, hamming_distance(fp, other, self.bits))
                for doc_id, other in self.fingerprints.items()]
        hits = [h for h in hits if h[1] <= limit]
        return sorted(hits, key=lambda h: (h[1], h[0]))

    def is_duplicate(self, text, max_distance=None):
        return bool(self.query(text, max_distance))

    def duplicate_pairs(self, max_distance=None):
        """All [(id_a, id_b, distance)] pairs within threshold."""
        limit = self.max_distance if max_distance is None else max_distance
        if not isinstance(limit, int) or not 0 <= limit <= self.bits:
            raise ValueError("max_distance must be between 0 and bits")
        ids = sorted(self.fingerprints)
        pairs = []
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                d = hamming_distance(self.fingerprints[a],
                                     self.fingerprints[b], self.bits)
                if d <= limit:
                    pairs.append((a, b, d))
        return sorted(pairs, key=lambda p: (p[2], p[0], p[1]))
