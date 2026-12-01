"""NLP data augmentation: make new training sentences from old ones.

Four classic EDA-style operations, all driven by a small built-in
synonym map (no external dictionary needed):

- synonym swap: replace a word with one of its synonyms
- random deletion: drop a word (never a protected key word, and never
  so many that the sentence collapses)
- random swap: swap the positions of two words
- random insertion: insert a synonym of an existing word

``keep_words`` protects the content words that must survive in every
variant, so augmented sentences still carry the original meaning.
"""

import random
import re

__all__ = ["SYNONYMS", "FILLERS", "DEMO_SENTENCE", "DEMO_KEEP_WORDS",
           "TextAugmenter"]

_WORD_RE = re.compile(r"[a-z]+")

SYNONYMS = {
    "quick": ["fast", "rapid", "speedy"],
    "happy": ["glad", "joyful", "pleased"],
    "big": ["large", "huge", "enormous"],
    "learn": ["study", "master"],
    "fun": ["enjoyable", "entertaining"],
    "easy": ["simple", "straightforward"],
    "good": ["great", "excellent", "fine"],
    "fast": ["quick", "rapid"],
    "small": ["tiny", "little"],
    "smart": ["clever", "bright"],
    "build": ["create", "make", "construct"],
    "start": ["begin", "commence"],
    "help": ["assist", "aid"],
    "use": ["utilise", "employ"],
    "important": ["crucial", "vital", "key"],
}

FILLERS = ["really", "very", "quite", "truly"]

DEMO_SENTENCE = "Learning python programming is fun and easy for beginners"
DEMO_KEEP_WORDS = {"python", "programming", "learning"}


def _words(text):
    """Lower-case alphabetic words of *text* (punctuation dropped)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    words = _WORD_RE.findall(text.lower())
    if not words:
        raise ValueError("text contains no words")
    return words


class TextAugmenter:
    """Seeded sentence augmenter with four operations."""

    OPERATIONS = ("synonym_swap", "random_deletion",
                  "random_swap", "random_insertion")

    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def synonym_swap(self, words, keep_words=frozenset()):
        """Replace one swappable word with a synonym; words unchanged
        if no word has a synonym."""
        candidates = [i for i, word in enumerate(words)
                      if word in SYNONYMS and word not in keep_words]
        if not candidates:
            return list(words)
        index = self.rng.choice(candidates)
        result = list(words)
        result[index] = self.rng.choice(SYNONYMS[words[index]])
        return result

    def random_deletion(self, words, keep_words=frozenset(), p=0.2):
        """Drop each non-key word with probability *p*, but keep at
        least half the words (and at least 3) so the sentence survives."""
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")
        min_keep = max(3, (len(words) + 1) // 2)
        kept = [word for word in words
                if word in keep_words or self.rng.random() >= p]
        if len(kept) < min_keep:
            # Restore randomly dropped words until the floor is met.
            dropped = [word for word in words if word not in kept]
            self.rng.shuffle(dropped)
            kept = sorted(kept + dropped[:min_keep - len(kept)],
                          key=lambda w: words.index(w))
        return kept

    def random_swap(self, words):
        """Swap the positions of two different words."""
        if len(words) < 2:
            return list(words)
        i, j = self.rng.sample(range(len(words)), 2)
        result = list(words)
        result[i], result[j] = result[j], result[i]
        return result

    def random_insertion(self, words, keep_words=frozenset()):
        """Insert a synonym of an existing word at a random position;
        falls back to a filler word if nothing has a synonym."""
        candidates = [word for word in words if word in SYNONYMS]
        if candidates:
            new_word = self.rng.choice(SYNONYMS[self.rng.choice(candidates)])
        else:
            new_word = self.rng.choice(FILLERS)
        result = list(words)
        result.insert(self.rng.randrange(len(result) + 1), new_word)
        return result

    def augment(self, text, n=4, keep_words=None):
        """Return *n* augmented variants of *text*.

        Each variant applies one randomly chosen operation. Every
        variant keeps all *keep_words* (default: none protected).

        Raises:
            TypeError: if *text* is not a string.
            ValueError: if *text* has no words, *n* < 1, or a keep
                word is absent from the text.
        """
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be a positive integer")
        words = _words(text)
        keep = frozenset(word.lower() for word in (keep_words or ()))
        missing = sorted(word for word in keep if word not in words)
        if missing:
            raise ValueError(f"keep words not in text: {', '.join(missing)}")
        variants = []
        for _ in range(n):
            operation = self.rng.choice(self.OPERATIONS)
            if operation == "synonym_swap":
                new_words = self.synonym_swap(words, keep)
            elif operation == "random_deletion":
                new_words = self.random_deletion(words, keep)
            elif operation == "random_swap":
                new_words = self.random_swap(words)
            else:
                new_words = self.random_insertion(words, keep)
            sentence = " ".join(new_words)
            variants.append(sentence[0].upper() + sentence[1:])
        return variants
