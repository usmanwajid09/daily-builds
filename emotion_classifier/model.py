"""Emotion classifier for short texts: joy, anger, sadness, fear.

Combines a small hand-built emotion lexicon with a multinomial
Naive Bayes classifier (Laplace smoothing) trained on built-in
example sentences.  Only the standard library is used.
"""

import math
import re

__all__ = [
    "EMOTIONS",
    "LEXICON",
    "TEST_SET",
    "TRAIN_SET",
    "EmotionClassifier",
    "lexicon_scores",
    "tokenize",
]

EMOTIONS = ["joy", "anger", "sadness", "fear"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words strongly associated with one emotion (word -> emotion).
LEXICON = {
    # joy
    "happy": "joy", "delighted": "joy", "excited": "joy", "wonderful": "joy",
    "amazing": "joy", "great": "joy", "love": "joy", "joyful": "joy",
    "cheerful": "joy", "thrilled": "joy", "fantastic": "joy", "smile": "joy",
    "laugh": "joy", "celebrate": "joy", "proud": "joy", "win": "joy",
    # anger
    "angry": "anger", "furious": "anger", "mad": "anger", "hate": "anger",
    "annoyed": "anger", "rage": "anger", "outraged": "anger",
    "frustrated": "anger", "insult": "anger", "shout": "anger",
    "terrible": "anger", "awful": "anger",
    # sadness
    "sad": "sadness", "unhappy": "sadness", "cry": "sadness", "tears": "sadness",
    "lonely": "sadness", "heartbroken": "sadness", "depressed": "sadness",
    "grief": "sadness", "sorry": "sadness", "miss": "sadness",
    "disappointed": "sadness", "hopeless": "sadness",
    # fear
    "afraid": "fear", "scared": "fear", "terrified": "fear", "fear": "fear",
    "worried": "fear", "anxious": "fear", "nervous": "fear", "panic": "fear",
    "danger": "fear", "dark": "fear", "nightmare": "fear", "trembling": "fear",
}

# (sentence, emotion) pairs used for training.
TRAIN_SET = [
    ("I am so happy and excited about the wonderful news today", "joy"),
    ("What an amazing day, I feel delighted and cheerful", "joy"),
    ("I love this fantastic gift, it makes me smile and laugh", "joy"),
    ("We won the match and celebrated with great joy all evening", "joy"),
    ("I am thrilled and proud of my wonderful achievement today", "joy"),
    ("I am so angry and furious about this terrible mistake", "anger"),
    ("He made me mad with his rude insult and shouting", "anger"),
    ("I hate this awful service, it is frustrating and annoying", "anger"),
    ("She was outraged and shouted in rage at the unfair decision", "anger"),
    ("This terrible delay makes me frustrated and annoyed", "anger"),
    ("I feel so sad and lonely since my friend moved away", "sadness"),
    ("Tears filled my eyes and I cried all night in grief", "sadness"),
    ("I am heartbroken and disappointed by the sad news", "sadness"),
    ("He felt depressed and hopeless after losing his job", "sadness"),
    ("I miss my grandmother and feel unhappy and sorry", "sadness"),
    ("I am afraid of the dark and scared of the storm", "fear"),
    ("She felt terrified and nervous before the big exam", "fear"),
    ("I am worried and anxious about the danger ahead", "fear"),
    ("Panic spread as the nightmare left me trembling with fear", "fear"),
    ("He was scared and nervous walking alone in the dark night", "fear"),
]

# Held-out sentences, never seen in training.
TEST_SET = [
    ("I feel happy and delighted on this wonderful day", "joy"),
    ("What a fantastic win, I am thrilled and cheerful", "joy"),
    ("I am furious and angry about this awful insult", "anger"),
    ("This makes me so mad and frustrated", "anger"),
    ("I feel sad and lonely and want to cry", "sadness"),
    ("The sad news left me heartbroken and in tears", "sadness"),
    ("I am scared and afraid of the dark storm", "fear"),
    ("She was anxious and worried about the danger", "fear"),
]


def tokenize(text):
    """Split *text* into lower-case alphanumeric tokens.

    Raises:
        TypeError: if *text* is not a string.
        ValueError: if *text* contains no tokens.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no searchable tokens")
    return tokens


def lexicon_scores(text):
    """Count lexicon words per emotion in *text*; return {emotion: count}."""
    scores = {emotion: 0 for emotion in EMOTIONS}
    for token in tokenize(text):
        emotion = LEXICON.get(token)
        if emotion:
            scores[emotion] += 1
    return scores


class EmotionClassifier:
    """Naive Bayes emotion classifier, backed by the emotion lexicon."""

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self._log_prior = {}
        self._log_likelihood = {}
        self._vocab = set()
        self._fitted = False

    def fit(self, texts, labels):
        """Train on parallel lists of texts and emotion labels.

        Raises:
            ValueError: if the inputs are empty, mismatched in length,
                or contain a label outside EMOTIONS.
        """
        if not texts or not labels:
            raise ValueError("texts and labels must not be empty")
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        for label in labels:
            if label not in EMOTIONS:
                raise ValueError(f"unknown emotion: {label!r} "
                                 f"(expected one of {EMOTIONS})")
        counts = {emotion: 0 for emotion in EMOTIONS}
        word_counts = {emotion: {} for emotion in EMOTIONS}
        totals = {emotion: 0 for emotion in EMOTIONS}
        for text, label in zip(texts, labels):
            counts[label] += 1
            for token in tokenize(text):
                self._vocab.add(token)
                word_counts[label][token] = word_counts[label].get(token, 0) + 1
                totals[label] += 1
        vocab_size = len(self._vocab)
        total = len(labels)
        self._log_prior = {
            e: math.log(counts[e] / total) for e in EMOTIONS
        }
        self._log_likelihood = {}
        for emotion in EMOTIONS:
            self._log_likelihood[emotion] = {}
            for token in self._vocab:
                prob = (word_counts[emotion].get(token, 0) + self.alpha) / (
                    totals[emotion] + self.alpha * vocab_size
                )
                self._log_likelihood[emotion][token] = math.log(prob)
            self._log_likelihood[emotion][None] = math.log(
                self.alpha / (totals[emotion] + self.alpha * vocab_size)
            )
        self._fitted = True
        return self

    def _scores(self, text):
        if not self._fitted:
            raise ValueError("classifier has not been fitted yet; call fit()")
        tokens = tokenize(text)
        scores = {}
        for emotion in EMOTIONS:
            score = self._log_prior[emotion]
            for token in tokens:
                score += self._log_likelihood[emotion].get(
                    token, self._log_likelihood[emotion][None]
                )
            scores[emotion] = score
        return scores

    def predict(self, text):
        """Return the most likely emotion for *text*.

        Ties between the classifier and a clear lexicon signal are
        resolved in favour of the lexicon when it is unambiguous.
        """
        scores = self._scores(text)
        best = max(scores, key=scores.get)
        lex = lexicon_scores(text)
        top_lex = max(lex, key=lex.get)
        if lex[top_lex] >= 2 and lex[top_lex] > max(
            v for k, v in lex.items() if k != top_lex
        ):
            return top_lex
        return best

    def predict_proba(self, text):
        """Return {emotion: probability} for *text* (sums to 1)."""
        scores = self._scores(text)
        top = max(scores.values())
        exps = {e: math.exp(s - top) for e, s in scores.items()}
        total = sum(exps.values())
        return {e: v / total for e, v in exps.items()}

    def accuracy(self, texts, labels):
        """Fraction of *texts* whose predicted emotion matches *labels*."""
        if not texts or not labels:
            raise ValueError("texts and labels must not be empty")
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        correct = sum(
            self.predict(t) == label for t, label in zip(texts, labels)
        )
        return correct / len(labels)


def train_default():
    """Return an EmotionClassifier fitted on the built-in TRAIN_SET."""
    clf = EmotionClassifier()
    clf.fit([t for t, _ in TRAIN_SET], [label for _, label in TRAIN_SET])
    return clf


def evaluate():
    """Accuracy of the default classifier on the held-out TEST_SET."""
    clf = train_default()
    return clf.accuracy(
        [t for t, _ in TEST_SET], [label for _, label in TEST_SET]
    )
