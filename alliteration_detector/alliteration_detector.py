"""Alliteration and assonance detection in text (spelling heuristic).

Alliteration is consecutive words starting with the same *sound*, so
initial spelling is mapped to a rough sound first: ``ph`` -> f (phone/
fun alliterate), ``kn``/``gn`` -> n, ``wr`` -> r, ``ps`` -> s, soft
``c`` -> s, soft ``g`` -> j, and ``sh``/``ch``/``th``/``wh`` stay as
units.  It is still a heuristic -- *ch* in *chorus* is really k, and
stress (which decides real alliteration) is not modelled.

Assonance here is the simpler bonus check: words sharing their first
vowel letter.
"""

import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z']+")
_VOWELS = frozenset("aeiou")


def _words(text):
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    words = [w.strip("'") for w in _WORD_RE.findall(text.lower())]
    words = [w for w in words if w]
    if not words:
        raise ValueError(f"text must contain at least one word, got {text!r}")
    return words


def initial_sound(word):
    """Rough initial sound of a word, e.g. 'phone' -> 'f', 'ship' -> 'sh'."""
    words = _words(word)
    if len(words) != 1:
        raise ValueError(f"word must be a single word, got {word!r}")
    w = words[0]
    for prefix, sound in (("kn", "n"), ("gn", "n"), ("wr", "r"), ("ps", "s"),
                          ("ph", "f"), ("sh", "sh"), ("ch", "ch"),
                          ("th", "th"), ("wh", "wh"), ("qu", "kw")):
        if w.startswith(prefix):
            return sound
    first = w[0]
    if first == "c":
        return "s" if len(w) > 1 and w[1] in "eiy" else "k"
    if first == "g":
        return "j" if len(w) > 1 and w[1] in "ei" else "g"
    if first == "x":
        return "z"
    return first


def find_alliteration_runs(text, min_run=2):
    """Runs of >= ``min_run`` consecutive words with the same initial sound.

    Each run is {'sound', 'words', 'start_index', 'length'} where
    start_index is the word position in the text.
    """
    if not isinstance(min_run, int) or isinstance(min_run, bool) or min_run < 2:
        raise ValueError(f"min_run must be an integer >= 2, got {min_run!r}")
    words = _words(text)
    sounds = [initial_sound(w) for w in words]
    runs, start = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or sounds[i] != sounds[start]:
            if i - start >= min_run:
                runs.append({"sound": sounds[start], "words": words[start:i],
                             "start_index": start, "length": i - start})
            start = i
    return runs


def alliteration_score(text):
    """Fraction of adjacent word pairs sharing an initial sound (0..1)."""
    words = _words(text)
    if len(words) < 2:
        return 0.0
    sounds = [initial_sound(w) for w in words]
    matched = sum(1 for a, b in zip(sounds, sounds[1:]) if a == b)
    return matched / (len(words) - 1)


def first_vowel(word):
    """First vowel letter (aeiou) of a word, or None if it has none."""
    words = _words(word)
    if len(words) != 1:
        raise ValueError(f"word must be a single word, got {word!r}")
    for c in words[0]:
        if c in _VOWELS:
            return c
    return None


def find_assonance(text, min_count=2):
    """Groups of words sharing a first vowel, most frequent first.

    Returns [{'vowel', 'words', 'count'}] for vowels used by at least
    ``min_count`` words.  Words with no aeiou vowel are skipped.
    """
    if not isinstance(min_count, int) or isinstance(min_count, bool) or min_count < 2:
        raise ValueError(f"min_count must be an integer >= 2, got {min_count!r}")
    groups = {}
    for w in _words(text):
        vowel = first_vowel(w)
        if vowel is not None:
            groups.setdefault(vowel, []).append(w)
    result = [{"vowel": v, "words": ws, "count": len(ws)}
              for v, ws in groups.items() if len(ws) >= min_count]
    return sorted(result, key=lambda g: (-g["count"], g["vowel"]))


def analyze_text(text):
    """Bundle: word count, runs, score, dominant sound, assonance groups."""
    words = _words(text)
    runs = find_alliteration_runs(text)
    sounds = Counter(initial_sound(w) for w in words)
    return {
        "word_count": len(words),
        "runs": runs,
        "run_count": len(runs),
        "longest_run": max((r["length"] for r in runs), default=0),
        "score": alliteration_score(text),
        "most_common_initial": sounds.most_common(1)[0],
        "assonance": find_assonance(text),
    }
