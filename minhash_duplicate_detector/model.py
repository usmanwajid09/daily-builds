"""Near-duplicate document detection via MinHash signatures + LSH banding.

Each document is shingled into word n-grams, hashed into a MinHash
signature, and indexed into LSH bands so only likely-duplicate pairs
are compared. The fraction of equal signature entries estimates the
Jaccard similarity of the shingle sets. Pure Python + numpy.
"""
import hashlib
import re
from collections import defaultdict

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _shingles(text, shingle_size):
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < shingle_size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + shingle_size])
            for i in range(len(tokens) - shingle_size + 1)}


def _hash(shingle, seed):
    digest = hashlib.md5(("%d:%s" % (seed, shingle)).encode("utf-8")).hexdigest()
    return int(digest, 16)


class MinHashDuplicateDetector:
    """MinHash + LSH near-duplicate detection over added documents."""

    def __init__(self, num_perm=64, num_bands=16, shingle_size=5):
        if not isinstance(num_perm, int) or num_perm <= 0:
            raise ValueError("num_perm must be a positive integer")
        if not isinstance(num_bands, int) or num_bands <= 0:
            raise ValueError("num_bands must be a positive integer")
        if num_perm % num_bands != 0:
            raise ValueError("num_perm (%d) must be divisible by num_bands (%d)"
                             % (num_perm, num_bands))
        if not isinstance(shingle_size, int) or shingle_size <= 0:
            raise ValueError("shingle_size must be a positive integer")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.shingle_size = shingle_size
        self._signatures = {}
        self._shingle_sets = {}

    def _signature(self, shingle_set):
        return [min(_hash(shingle, seed) for shingle in shingle_set)
                for seed in range(self.num_perm)]

    def add_document(self, doc_id, text):
        """Add a document. Raises ValueError on empty text or duplicate id."""
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("doc_id must be a non-empty string")
        if doc_id in self._signatures:
            raise ValueError("document id %r already exists" % doc_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        shingle_set = _shingles(text, self.shingle_size)
        if not shingle_set:
            raise ValueError("text produced no shingles")
        self._shingle_sets[doc_id] = shingle_set
        self._signatures[doc_id] = self._signature(shingle_set)
        return self

    def signature(self, doc_id):
        """Return the MinHash signature list for a document id."""
        if doc_id not in self._signatures:
            raise ValueError("unknown document id %r" % doc_id)
        return list(self._signatures[doc_id])

    @staticmethod
    def jaccard_estimate(sig_a, sig_b):
        """Estimated Jaccard similarity from two equal-length signatures."""
        if len(sig_a) != len(sig_b) or len(sig_a) == 0:
            raise ValueError("signatures must be non-empty and the same length")
        matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return matches / len(sig_a)

    def exact_jaccard(self, doc_id_a, doc_id_b):
        """True Jaccard similarity of the two documents' shingle sets."""
        if doc_id_a not in self._shingle_sets or doc_id_b not in self._shingle_sets:
            raise ValueError("unknown document id: %r / %r" % (doc_id_a, doc_id_b))
        set_a = self._shingle_sets[doc_id_a]
        set_b = self._shingle_sets[doc_id_b]
        if not set_a and not set_b:
            return 1.0
        return len(set_a & set_b) / len(set_a | set_b)

    def candidate_pairs(self):
        """Pairs sharing at least one LSH band bucket (likely duplicates)."""
        buckets = defaultdict(list)
        for doc_id, sig in self._signatures.items():
            for band in range(self.num_bands):
                start = band * self.rows_per_band
                key = (band, tuple(sig[start:start + self.rows_per_band]))
                buckets[key].append(doc_id)
        pairs = set()
        for doc_ids in buckets.values():
            for i in range(len(doc_ids)):
                for j in range(i + 1, len(doc_ids)):
                    pairs.add(tuple(sorted((doc_ids[i], doc_ids[j]))))
        return sorted(pairs)

    def find_duplicates(self, threshold=0.5):
        """Near-duplicate pairs with estimated Jaccard >= threshold.

        Returns a list of dicts sorted by estimated similarity, highest
        first. Only LSH candidate pairs are scored.
        """
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        results = []
        for doc_a, doc_b in self.candidate_pairs():
            est = self.jaccard_estimate(self._signatures[doc_a],
                                         self._signatures[doc_b])
            if est >= threshold:
                results.append({
                    "doc_a": doc_a,
                    "doc_b": doc_b,
                    "estimated_jaccard": round(est, 4),
                    "exact_jaccard": round(self.exact_jaccard(doc_a, doc_b), 4),
                })
        results.sort(key=lambda r: r["estimated_jaccard"], reverse=True)
        return results
