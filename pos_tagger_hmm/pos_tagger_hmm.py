"""Hidden Markov Model part-of-speech tagger with Viterbi decoding.

Trained on a small built-in tagged corpus (no external data). Unknown
words are handled with suffix heuristics plus an open-class prior, so
the tagger still produces sensible tags for words it never saw.
Standard library only.
"""

import math
from collections import Counter, defaultdict

__all__ = ["POSTaggerHMM", "tag", "TRAINING_CORPUS", "TAGSET"]

TAGSET = ["DET", "NOUN", "VERB", "ADJ", "ADV", "PRON", "PREP", "CONJ", "NUM", "PUNCT"]

# Small hand-tagged training corpus: (word, tag) sentences.
TRAINING_CORPUS = [
    [("The", "DET"), ("quick", "ADJ"), ("brown", "ADJ"), ("fox", "NOUN"), ("jumps", "VERB"), ("over", "PREP"), ("the", "DET"), ("lazy", "ADJ"), ("dog", "NOUN"), (".", "PUNCT")],
    [("She", "PRON"), ("reads", "VERB"), ("a", "DET"), ("long", "ADJ"), ("book", "NOUN"), ("every", "DET"), ("night", "NOUN"), (".", "PUNCT")],
    [("They", "PRON"), ("quickly", "ADV"), ("ran", "VERB"), ("to", "PREP"), ("the", "DET"), ("big", "ADJ"), ("house", "NOUN"), (".", "PUNCT")],
    [("I", "PRON"), ("like", "VERB"), ("hot", "ADJ"), ("coffee", "NOUN"), ("and", "CONJ"), ("cold", "ADJ"), ("milk", "NOUN"), (".", "PUNCT")],
    [("The", "DET"), ("cat", "NOUN"), ("sat", "VERB"), ("on", "PREP"), ("the", "DET"), ("warm", "ADJ"), ("mat", "NOUN"), (".", "PUNCT")],
    [("He", "PRON"), ("slowly", "ADV"), ("opened", "VERB"), ("the", "DET"), ("old", "ADJ"), ("door", "NOUN"), (".", "PUNCT")],
    [("We", "PRON"), ("bought", "VERB"), ("three", "NUM"), ("red", "ADJ"), ("apples", "NOUN"), ("yesterday", "ADV"), (".", "PUNCT")],
    [("Birds", "NOUN"), ("sing", "VERB"), ("sweetly", "ADV"), ("in", "PREP"), ("the", "DET"), ("morning", "NOUN"), (".", "PUNCT")],
    [("This", "DET"), ("is", "VERB"), ("a", "DET"), ("very", "ADV"), ("good", "ADJ"), ("idea", "NOUN"), (".", "PUNCT")],
    [("My", "DET"), ("friend", "NOUN"), ("writes", "VERB"), ("beautiful", "ADJ"), ("poems", "NOUN"), (".", "PUNCT")],
    [("The", "DET"), ("children", "NOUN"), ("played", "VERB"), ("happily", "ADV"), ("in", "PREP"), ("the", "DET"), ("garden", "NOUN"), (".", "PUNCT")],
    [("A", "DET"), ("small", "ADJ"), ("bird", "NOUN"), ("flew", "VERB"), ("over", "PREP"), ("the", "DET"), ("tall", "ADJ"), ("tree", "NOUN"), (".", "PUNCT")],
    [("She", "PRON"), ("sang", "VERB"), ("a", "DET"), ("soft", "ADJ"), ("song", "NOUN"), ("while", "CONJ"), ("he", "PRON"), ("listened", "VERB"), (".", "PUNCT")],
    [("Two", "NUM"), ("dogs", "NOUN"), ("chased", "VERB"), ("the", "DET"), ("fast", "ADJ"), ("ball", "NOUN"), (".", "PUNCT")],
    [("It", "PRON"), ("was", "VERB"), ("a", "DET"), ("dark", "ADJ"), ("and", "CONJ"), ("stormy", "ADJ"), ("night", "NOUN"), (".", "PUNCT")],
    [("The", "DET"), ("teacher", "NOUN"), ("gave", "VERB"), ("us", "PRON"), ("five", "NUM"), ("hard", "ADJ"), ("questions", "NOUN"), (".", "PUNCT")],
    [("Please", "ADV"), ("close", "VERB"), ("the", "DET"), ("window", "NOUN"), ("now", "ADV"), (".", "PUNCT")],
    [("He", "PRON"), ("is", "VERB"), ("an", "DET"), ("honest", "ADJ"), ("man", "NOUN"), (".", "PUNCT")],
    [("The", "DET"), ("river", "NOUN"), ("flows", "VERB"), ("gently", "ADV"), ("through", "PREP"), ("the", "DET"), ("green", "ADJ"), ("valley", "NOUN"), (".", "PUNCT")],
    [("We", "PRON"), ("will", "VERB"), ("meet", "VERB"), ("at", "PREP"), ("noon", "NOUN"), (".", "PUNCT")],
    [("Her", "DET"), ("bright", "ADJ"), ("smile", "NOUN"), ("made", "VERB"), ("everyone", "PRON"), ("happy", "ADJ"), (".", "PUNCT")],
    [("The", "DET"), ("train", "NOUN"), ("arrived", "VERB"), ("late", "ADV"), ("because", "CONJ"), ("of", "PREP"), ("the", "DET"), ("rain", "NOUN"), (".", "PUNCT")],
    [("Dogs", "NOUN"), ("bark", "VERB"), ("loudly", "ADV"), ("at", "PREP"), ("strangers", "NOUN"), (".", "PUNCT")],
    [("I", "PRON"), ("saw", "VERB"), ("ten", "NUM"), ("birds", "NOUN"), ("near", "PREP"), ("the", "DET"), ("lake", "NOUN"), (".", "PUNCT")],
    [("A", "DET"), ("brave", "ADJ"), ("knight", "NOUN"), ("fought", "VERB"), ("the", "DET"), ("fierce", "ADJ"), ("dragon", "NOUN"), (".", "PUNCT")],
    [("She", "PRON"), ("never", "ADV"), ("forgets", "VERB"), ("her", "DET"), ("keys", "NOUN"), (".", "PUNCT")],
    [("The", "DET"), ("sun", "NOUN"), ("shines", "VERB"), ("brightly", "ADV"), ("today", "ADV"), (".", "PUNCT")],
    [("They", "PRON"), ("built", "VERB"), ("a", "DET"), ("new", "ADJ"), ("bridge", "NOUN"), ("over", "PREP"), ("the", "DET"), ("wide", "ADJ"), ("river", "NOUN"), (".", "PUNCT")],
    [("Can", "VERB"), ("you", "PRON"), ("help", "VERB"), ("me", "PRON"), ("with", "PREP"), ("this", "DET"), ("problem", "NOUN"), ("?", "PUNCT")],
    [("The", "DET"), ("old", "ADJ"), ("man", "NOUN"), ("walked", "VERB"), ("slowly", "ADV"), ("home", "NOUN"), (".", "PUNCT")],
    # Sentences ending in a verb or a question mark: without them the
    # VERB -> PUNCT and PRON -> PUNCT transitions never occur, and
    # Viterbi then avoids tagging a final verb (or "?") correctly.
    [("The", "DET"), ("baby", "NOUN"), ("cried", "VERB"), (".", "PUNCT")],
    [("He", "PRON"), ("works", "VERB"), (".", "PUNCT")],
    [("They", "PRON"), ("arrived", "VERB"), (".", "PUNCT")],
    [("It", "PRON"), ("rained", "VERB"), (".", "PUNCT")],
    [("The", "DET"), ("dog", "NOUN"), ("barked", "VERB"), ("!", "PUNCT")],
    [("Stop", "VERB"), ("!", "PUNCT")],
    [("Did", "VERB"), ("you", "PRON"), ("see", "VERB"), ("it", "PRON"), ("?", "PUNCT")],
    [("Are", "VERB"), ("you", "PRON"), ("ready", "ADJ"), ("?", "PUNCT")],
    [("Can", "VERB"), ("she", "PRON"), ("swim", "VERB"), ("?", "PUNCT")],
    [("Will", "VERB"), ("they", "PRON"), ("come", "VERB"), ("?", "PUNCT")],
]

# Suffix -> most likely tag for unknown words, with a weight.
_SUFFIX_RULES = [
    ("ly", "ADV", 0.85),
    ("ing", "VERB", 0.6),
    ("ed", "VERB", 0.6),
    ("es", "VERB", 0.4),
    ("s", "NOUN", 0.4),
    ("ous", "ADJ", 0.8),
    ("ful", "ADJ", 0.8),
    ("able", "ADJ", 0.8),
    ("ible", "ADJ", 0.8),
    ("ive", "ADJ", 0.7),
    ("al", "ADJ", 0.6),
    ("tion", "NOUN", 0.85),
    ("sion", "NOUN", 0.85),
    ("ness", "NOUN", 0.85),
    ("ment", "NOUN", 0.8),
    ("ity", "NOUN", 0.8),
    ("er", "NOUN", 0.45),
    ("est", "ADJ", 0.6),
]

# Prior over tags for a completely unknown word (open classes dominate).
_OPEN_CLASS_PRIOR = {
    "NOUN": 0.45, "VERB": 0.20, "ADJ": 0.20, "ADV": 0.10,
    "PRON": 0.02, "PREP": 0.01, "CONJ": 0.01, "DET": 0.005,
    "NUM": 0.003, "PUNCT": 0.002,
}


class POSTaggerHMM:
    """First-order HMM POS tagger trained on TRAINING_CORPUS.

    Transition and emission probabilities use add-k smoothing. Decoding
    is Viterbi in log space.
    """

    def __init__(self, corpus=None, smoothing=0.1):
        self.corpus = corpus if corpus is not None else TRAINING_CORPUS
        if not self.corpus:
            raise ValueError("training corpus must not be empty")
        self.smoothing = smoothing
        self.tags = TAGSET
        self._train()

    def _train(self):
        self._start = Counter()
        self._trans = defaultdict(Counter)   # tag -> Counter(next tag)
        self._emit = defaultdict(Counter)    # tag -> Counter(word lower)
        self._tag_totals = Counter()
        self._vocab = set()
        for sentence in self.corpus:
            prev = None
            for word, tag in sentence:
                if tag not in self.tags:
                    raise ValueError("unknown tag in corpus: %r" % tag)
                w = word.lower()
                self._vocab.add(w)
                self._emit[tag][w] += 1
                self._tag_totals[tag] += 1
                if prev is None:
                    self._start[tag] += 1
                else:
                    self._trans[prev][tag] += 1
                prev = tag

    def _log_start(self, tag):
        total = sum(self._start.values())
        count = self._start.get(tag, 0)
        prob = (count + self.smoothing) / (total + self.smoothing * len(self.tags))
        return math.log(prob)

    def _log_trans(self, prev_tag, tag):
        total = sum(self._trans[prev_tag].values())
        count = self._trans[prev_tag].get(tag, 0)
        prob = (count + self.smoothing) / (total + self.smoothing * len(self.tags))
        return math.log(prob)

    def _unknown_emission(self, word):
        """Emission log-probs for a word never seen in training."""
        lower = word.lower()
        dist = dict(_OPEN_CLASS_PRIOR)
        for suffix, tag, weight in _SUFFIX_RULES:
            if lower.endswith(suffix) and len(lower) > len(suffix) + 1:
                # The suffix tag takes `weight`; the rest keep their
                # relative proportions from the open-class prior.
                rest = 1.0 - weight
                base = sum(v for t, v in _OPEN_CLASS_PRIOR.items() if t != tag)
                dist = {
                    t: (weight if t == tag else rest * _OPEN_CLASS_PRIOR[t] / base)
                    for t in self.tags
                }
                break
        if word[:1].isupper():
            # Sentence-initial capital is common; a mid-sentence capital
            # strongly suggests a proper noun.
            dist = {t: (0.7 if t == "NOUN" else 0.3 * v / (1.0 - 0.45)) for t, v in dist.items()}
        if lower.isdigit():
            dist = {t: (0.9 if t == "NUM" else 0.1 * v / 0.997) for t, v in dist.items()}
        total = sum(dist.values())
        return {t: math.log(dist[t] / total) for t in self.tags}

    def _log_emit(self, tag, word):
        lower = word.lower()
        if lower in self._vocab or self._emit[tag].get(lower, 0) > 0:
            count = self._emit[tag].get(lower, 0)
            denom = self._tag_totals[tag] + self.smoothing * (len(self._vocab) + 1)
            return math.log((count + self.smoothing) / denom)
        return self._unknown_emission(word)[tag]

    def tag(self, sentence):
        """Tag a sentence (string or list of words).

        Returns a list of ``(word, tag)`` tuples. Punctuation tokens
        are split off automatically when a string is given.
        """
        if isinstance(sentence, str):
            if not sentence.strip():
                raise ValueError("sentence must not be empty")
            words = sentence.replace("?", " ?").replace(".", " .").replace(",", " ,").replace("!", " !").split()
        elif isinstance(sentence, (list, tuple)):
            if not sentence:
                raise ValueError("sentence must not be empty")
            words = list(sentence)
            for w in words:
                if not isinstance(w, str):
                    raise TypeError("words must be strings, got %r" % type(w).__name__)
        else:
            raise TypeError("sentence must be a str or a list of words")
        if not words:
            raise ValueError("sentence must not be empty")

        # Viterbi in log space.
        n = len(words)
        viterbi = [{} for _ in range(n)]
        backpointer = [{} for _ in range(n)]
        for tag in self.tags:
            viterbi[0][tag] = self._log_start(tag) + self._log_emit(tag, words[0])
        for t in range(1, n):
            for tag in self.tags:
                best_prev, best_score = None, float("-inf")
                emit = self._log_emit(tag, words[t])
                for prev in self.tags:
                    score = viterbi[t - 1][prev] + self._log_trans(prev, tag) + emit
                    if score > best_score:
                        best_score, best_prev = score, prev
                viterbi[t][tag] = best_score
                backpointer[t][tag] = best_prev
        best_last = max(self.tags, key=lambda tag: viterbi[n - 1][tag])
        tags = [best_last]
        for t in range(n - 1, 0, -1):
            tags.append(backpointer[t][tags[-1]])
        tags.reverse()
        return list(zip(words, tags))

    def accuracy(self, tagged_sentences):
        """Fraction of tokens tagged correctly on gold sentences of
        ``(word, tag)`` pairs."""
        if not tagged_sentences:
            raise ValueError("tagged_sentences must not be empty")
        correct = total = 0
        for sentence in tagged_sentences:
            words = [w for w, _ in sentence]
            predicted = self.tag(words)
            for (_, gold), (_, pred) in zip(sentence, predicted):
                total += 1
                correct += int(gold == pred)
        return correct / total if total else 0.0


def tag(sentence):
    """Tag ``sentence`` with a default-trained HMM tagger."""
    return POSTaggerHMM().tag(sentence)
