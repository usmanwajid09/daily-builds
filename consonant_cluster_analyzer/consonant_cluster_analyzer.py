"""Consonant cluster analysis (stdlib only).

A consonant cluster is a run of 2+ consonant letters with no vowel
between them: the onset ``str`` in *street*, the coda ``ngths`` in
*strengths*.  This module finds clusters (with onset/medial/coda
position), counts their frequency over a text, and gives a rough
pronounceability score that penalises very long clusters and words
with no vowel at all.

Spelling-based heuristic: ``y`` counts as a consonant, digraphs like
``sh`` count as two letters, and silent letters are not special-cased.
"""

import re
from collections import Counter

VOWELS = frozenset("aeiou")
CONSONANTS = frozenset("bcdfghjklmnpqrstvwxyz")

_WORD_RE = re.compile(r"[a-z']+")


def _validate_word(word):
    if not isinstance(word, str):
        raise ValueError(f"word must be a string, got {type(word).__name__}")
    cleaned = word.strip().lower().strip("'")
    if not cleaned:
        raise ValueError("word must not be empty")
    if not all(c.isalpha() or c == "'" for c in cleaned):
        raise ValueError(f"word must contain letters only, got {word!r}")
    return cleaned.replace("'", "")


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not _WORD_RE.findall(text.lower()):
        raise ValueError("text must contain at least one word")
    return text


def _validate_min_length(min_length):
    if isinstance(min_length, bool) or not isinstance(min_length, int):
        raise ValueError(
            f"min_length must be an integer, got {type(min_length).__name__}")
    if min_length < 1:
        raise ValueError(f"min_length must be >= 1, got {min_length}")
    return min_length


def find_clusters(word, min_length=2):
    """All consonant clusters in a word.

    Each cluster is a dict with ``cluster``, ``start``/``end`` offsets
    (end exclusive), ``length`` and ``position``: 'onset' (word-initial),
    'coda' (word-final) or 'medial'.
    """
    cleaned = _validate_word(word)
    _validate_min_length(min_length)
    clusters = []
    i = 0
    while i < len(cleaned):
        if cleaned[i] in CONSONANTS:
            j = i
            while j < len(cleaned) and cleaned[j] in CONSONANTS:
                j += 1
            if j - i >= min_length:
                if i == 0:
                    position = "onset"
                elif j == len(cleaned):
                    position = "coda"
                else:
                    position = "medial"
                clusters.append({
                    "cluster": cleaned[i:j],
                    "start": i,
                    "end": j,
                    "length": j - i,
                    "position": position,
                })
            i = j
        else:
            i += 1
    return clusters


def max_cluster_length(word):
    """Length of the longest consonant run (0 if the word is all vowels)."""
    cleaned = _validate_word(word)
    best = run = 0
    for ch in cleaned:
        run = run + 1 if ch in CONSONANTS else 0
        best = max(best, run)
    return best


def pronounceability_score(word):
    """Rough pronounceability in [0, 1]; 1 = easy CV-style word.

    Heuristic: start at 1, subtract 0.12 per consonant beyond two in
    each cluster, 0.25 if the word has no vowel, and a small penalty
    for a high consonant:vowel ratio.  Floored at 0.
    """
    cleaned = _validate_word(word)
    vowels = sum(1 for c in cleaned if c in VOWELS)
    consonants = len(cleaned) - vowels
    score = 1.0
    for cluster in find_clusters(cleaned):
        score -= 0.12 * max(0, cluster["length"] - 2)
    if vowels == 0:
        score -= 0.25
    else:
        ratio = consonants / vowels
        if ratio > 2:
            score -= 0.05 * (ratio - 2)
    return max(0.0, min(1.0, score))


def analyze_word(word):
    """Cluster profile of one word as a dict."""
    cleaned = _validate_word(word)
    clusters = find_clusters(cleaned)
    vowels = sum(1 for c in cleaned if c in VOWELS)
    return {
        "word": cleaned,
        "clusters": clusters,
        "cluster_count": len(clusters),
        "max_cluster_length": max_cluster_length(cleaned),
        "onset": next((c["cluster"] for c in clusters
                       if c["position"] == "onset"), ""),
        "coda": next((c["cluster"] for c in clusters
                      if c["position"] == "coda"), ""),
        "vowel_count": vowels,
        "consonant_count": len(cleaned) - vowels,
        "consonant_ratio": (len(cleaned) - vowels) / len(cleaned),
        "pronounceability": pronounceability_score(cleaned),
    }


def cluster_frequency(text, min_length=2):
    """Counter-style dict of cluster -> occurrences over a text."""
    _validate_text(text)
    _validate_min_length(min_length)
    counts = Counter()
    for word in _WORD_RE.findall(text.lower()):
        for cluster in find_clusters(word, min_length=min_length):
            counts[cluster["cluster"]] += 1
    return dict(counts)


def analyze_text(text):
    """Cluster statistics over a whole text as a dict."""
    _validate_text(text)
    words = _WORD_RE.findall(text.lower())
    profiles = [analyze_word(w) for w in words]
    frequency = cluster_frequency(text)
    total_clusters = sum(frequency.values())
    lengths = [c["length"] for p in profiles for c in p["clusters"]]
    hardest = min(profiles, key=lambda p: p["pronounceability"])
    return {
        "word_count": len(words),
        "total_clusters": total_clusters,
        "distinct_clusters": len(frequency),
        "cluster_frequency": frequency,
        "most_common_cluster": (Counter(frequency).most_common(1)[0]
                                if frequency else None),
        "max_cluster_length": max((p["max_cluster_length"]
                                   for p in profiles), default=0),
        "avg_cluster_length": (sum(lengths) / len(lengths)
                               if lengths else 0.0),
        "words_with_clusters": sum(1 for p in profiles
                                   if p["cluster_count"] > 0),
        "avg_pronounceability": (sum(p["pronounceability"]
                                     for p in profiles) / len(profiles)),
        "hardest_word": hardest["word"],
        "hardest_word_score": hardest["pronounceability"],
    }
