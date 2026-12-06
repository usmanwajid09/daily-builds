"""Brill transformation-based part-of-speech tagger (Brill, 1992).

Brill tagging works in two stages:

1. **Baseline** -- tag every word with its most frequent tag in the
   training corpus (unseen words get the overall most frequent tag).
2. **Transformations** -- learn an ordered list of rules of the form
   "change tag A to tag B when the context looks like X" (previous word,
   next word, previous tag, next tag, or the word's suffix).  Rules are
   learned greedily: at each step the rule with the largest net gain
   (errors fixed minus errors introduced) over the whole training corpus
   is kept, then applied, and learning repeats until no rule beats the
   minimum gain.

Everything is learned from the tagged sentences you supply -- no
external tagger, lexicon or NLTK is involved.
"""

from collections import Counter, defaultdict


class BrillTagger:
    """Transformation-based POS tagger learned from tagged sentences."""

    # Templates: (name, context extractor).
    # Each extractor receives (tokens, tags, i) and returns the context
    # value the rule conditions on, or None when it does not apply.
    TEMPLATES = (
        ("prev_word", lambda tokens, tags, i: tokens[i - 1] if i > 0 else None),
        ("next_word", lambda tokens, tags, i: tokens[i + 1] if i + 1 < len(tokens) else None),
        ("prev_tag", lambda tokens, tags, i: tags[i - 1] if i > 0 else None),
        ("next_tag", lambda tokens, tags, i: tags[i + 1] if i + 1 < len(tokens) else None),
        ("suffix2", lambda tokens, tags, i: tokens[i][-2:] if len(tokens[i]) >= 2 else None),
        ("suffix3", lambda tokens, tags, i: tokens[i][-3:] if len(tokens[i]) >= 3 else None),
    )

    def __init__(self):
        self.word_tags = {}
        self.default_tag = None
        self.rules = []  # list of (from_tag, to_tag, template, value)
        self._trained = False

    # -- training ------------------------------------------------------
    def train(self, tagged_sentences, max_rules=50, min_gain=1):
        """Learn baseline tags and transformation rules.

        Args:
            tagged_sentences: list of sentences, each a list of
                ``(word, tag)`` pairs.
            max_rules: stop after this many rules have been learned.
            min_gain: a rule must fix at least this many more errors
                than it introduces to be kept.

        Raises:
            ValueError: if the training data is empty or malformed.
        """
        if not isinstance(tagged_sentences, (list, tuple)) or not tagged_sentences:
            raise ValueError("tagged_sentences must be a non-empty list")
        sentences = []
        for sent in tagged_sentences:
            if not sent:
                raise ValueError("tagged sentences must not contain empty sentences")
            tokens, tags = [], []
            for pair in sent:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"each item must be a (word, tag) pair, got {pair!r}")
                word, tag = pair
                if not isinstance(word, str) or not word:
                    raise ValueError(f"word must be a non-empty string, got {word!r}")
                if not isinstance(tag, str) or not tag:
                    raise ValueError(f"tag must be a non-empty string, got {tag!r}")
                tokens.append(word)
                tags.append(tag)
            sentences.append((tokens, tags))
        if max_rules < 0:
            raise ValueError("max_rules must be >= 0")
        if min_gain < 1:
            raise ValueError("min_gain must be >= 1")

        word_tag_counts = defaultdict(Counter)
        tag_counts = Counter()
        for tokens, tags in sentences:
            for word, tag in zip(tokens, tags):
                word_tag_counts[word][tag] += 1
                tag_counts[tag] += 1
        self.word_tags = {
            word: counts.most_common(1)[0][0] for word, counts in word_tag_counts.items()
        }
        self.default_tag = tag_counts.most_common(1)[0][0]

        # Current (baseline, then progressively fixed) tags per sentence.
        current = [[self._baseline(word) for word in tokens] for tokens, _ in sentences]
        self.rules = []
        for _ in range(max_rules):
            best = self._best_rule(sentences, current)
            if best is None or best[0] < min_gain:
                break
            gain, rule = best
            self.rules.append(rule)
            self._apply_rule_to_corpus(sentences, current, rule)
        self._trained = True
        return self

    def _baseline(self, word):
        return self.word_tags.get(word, self.default_tag)

    def _best_rule(self, sentences, current):
        """Find the (gain, rule) with the largest net gain, or None."""
        # Candidate rules are generated from positions currently wrong.
        candidates = set()
        for (tokens, gold), tags in zip(sentences, current):
            for i, (pred, truth) in enumerate(zip(tags, gold)):
                if pred == truth:
                    continue
                for name, extract in self.TEMPLATES:
                    value = extract(tokens, tags, i)
                    if value is None:
                        continue
                    candidates.add((pred, truth, name, value))
        best_gain = 0
        best_rule = None
        # Sorted iteration keeps rule learning deterministic: ties in
        # gain are always broken the same way.
        for rule in sorted(candidates):
            gain = self._score_rule(sentences, current, rule)
            if gain > best_gain:
                best_gain = gain
                best_rule = rule
        if best_rule is None:
            return None
        return best_gain, best_rule

    def _score_rule(self, sentences, current, rule):
        """Net gain of applying ``rule`` to the whole corpus."""
        from_tag, to_tag, name, value = rule
        extract = dict(self.TEMPLATES)[name]
        gain = 0
        for (tokens, gold), tags in zip(sentences, current):
            for i, (pred, truth) in enumerate(zip(tags, gold)):
                if pred != from_tag:
                    continue
                if extract(tokens, tags, i) != value:
                    continue
                if truth == to_tag:
                    gain += 1  # fixes an error
                elif truth == from_tag:
                    gain -= 1  # introduces an error
        return gain

    def _apply_rule_to_corpus(self, sentences, current, rule):
        from_tag, to_tag, name, value = rule
        extract = dict(self.TEMPLATES)[name]
        for (tokens, _gold), tags in zip(sentences, current):
            for i, pred in enumerate(tags):
                if pred == from_tag and extract(tokens, tags, i) == value:
                    tags[i] = to_tag

    # -- tagging -------------------------------------------------------
    def tag(self, tokens):
        """Tag a list of word tokens, returning ``[(word, tag), ...]``.

        Raises:
            RuntimeError: if the tagger has not been trained yet.
        """
        if not self._trained:
            raise RuntimeError("tagger has not been trained yet -- call train() first")
        if not isinstance(tokens, (list, tuple)):
            raise TypeError("tokens must be a list of strings")
        for token in tokens:
            if not isinstance(token, str) or not token:
                raise ValueError("every token must be a non-empty string")
        tags = [self._baseline(word) for word in tokens]
        for from_tag, to_tag, name, value in self.rules:
            extract = dict(self.TEMPLATES)[name]
            for i, pred in enumerate(tags):
                if pred == from_tag and extract(tokens, tags, i) == value:
                    tags[i] = to_tag
        return list(zip(tokens, tags))

    @property
    def is_trained(self):
        return self._trained
