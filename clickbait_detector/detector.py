"""Clickbait headline detector, from scratch (stdlib only).

Approach
--------
1. ``extract_features(headline)`` turns a headline into a small bag of
   hand-crafted lexical/style features: superlatives, digits, listicle
   numbers, question words, second-person pronouns, clickbait phrases
   ("you won't believe", "this one trick", ...), exclamation marks,
   all-caps words, vague demonstratives, question marks and length cues.
2. A small Multinomial Naive Bayes classifier (Laplace smoothing) is
   trained on a built-in labelled dataset of 50 headlines
   (25 clickbait / 25 not clickbait) with a deterministic 80/20
   train/test split (seed 42).

Public API
----------
``extract_features(headline) -> dict``
``train(headlines=None, labels=None) -> ClickbaitDetector``
``predict(headline, model=None) -> str``            ("clickbait" / "not_clickbait")
``predict_proba(headline, model=None) -> dict``     ({"clickbait": p, "not_clickbait": 1-p})
``evaluate(model=None, ...) -> dict``               (accuracy, precision, recall, ...)
``ClickbaitDetector``                               (fit / predict / predict_proba / evaluate)
``DATASET`` / ``split_dataset``                     (built-in data and the deterministic split)
"""

import math
import random
import re
from collections import Counter

__all__ = [
    "ClickbaitDetector",
    "DATASET",
    "LABELS",
    "evaluate",
    "extract_features",
    "predict",
    "predict_proba",
    "split_dataset",
    "train",
]

CLICKBAIT = "clickbait"
NOT_CLICKBAIT = "not_clickbait"
LABELS = (CLICKBAIT, NOT_CLICKBAIT)

# ---------------------------------------------------------------------------
# Feature vocabulary
# ---------------------------------------------------------------------------

SUPERLATIVES = {
    "best", "amazing", "incredible", "unbelievable", "shocking", "stunning",
    "mind-blowing", "mindblowing", "jaw-dropping", "jawdropping", "epic",
    "insane", "genius", "ultimate", "perfect", "worst", "greatest", "hottest",
    "craziest", "wildest", "unthinkable", "unreal", "phenomenal", "astonishing",
    "unbelievable", "miraculous", "revolutionary", "secret", "secrets",
}

QUESTION_WORDS = {"what", "why", "how", "when", "which", "who", "whom", "whose"}

SECOND_PERSON = {"you", "your", "yours", "yourself"}

VAGUE_DEMONSTRATIVES = {"this", "that", "these", "those"}

CLICKBAIT_PHRASES = (
    "you won't believe",
    "you wont believe",
    "won't believe",
    "wont believe",
    "this one trick",
    "one weird trick",
    "doctors hate",
    "doctors hate him",
    "what happens next",
    "you'll never guess",
    "you will never guess",
    "never guess",
    "blow your mind",
    "blows your mind",
    "change your life",
    "changed my life",
    "the truth about",
    "finally revealed",
    "the real reason",
    "number one will shock",
    "will shock you",
    "shocked the world",
    "no one expected",
    "nobody expected",
    "before it's too late",
    "everyone is talking",
    "going viral",
    "try this",
    "you need to see",
)

LISTICLE_WORDS = {
    "ways", "reasons", "things", "signs", "tips", "tricks", "facts",
    "photos", "pictures", "movies", "songs", "places", "foods", "habits",
    "mistakes", "secrets", "ideas", "steps", "rules", "lessons", "quotes",
}

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_CAPS_RE = re.compile(r"\b[A-Z]{2,}\b")


def _validate_headline(headline):
    """Raise TypeError/ValueError for bad input; return the stripped text."""
    if not isinstance(headline, str):
        raise TypeError(
            "headline must be a string, got %s" % type(headline).__name__
        )
    text = headline.strip()
    if not text:
        raise ValueError("headline must not be empty or whitespace-only")
    return text


def extract_features(headline):
    """Extract hand-crafted lexical/style features from a headline.

    Returns a dict of feature name -> count (0/1 for presence features,
    a small integer for count features). Raises ``TypeError`` if
    ``headline`` is not a string and ``ValueError`` if it is empty.
    """
    text = _validate_headline(headline)
    lowered = text.lower()
    words = _WORD_RE.findall(lowered)
    word_set = set(words)

    features = {}

    # Superlatives / hype words.
    features["has_superlative"] = int(bool(word_set & SUPERLATIVES))
    features["superlative_count"] = sum(1 for w in words if w in SUPERLATIVES)

    # Numbers and listicles ("7 ways...", "10 reasons...").
    features["has_number"] = int(any(ch.isdigit() for ch in text))
    features["digit_count"] = sum(ch.isdigit() for ch in text)
    features["is_listicle"] = int(
        bool(words)
        and words[0].isdigit()
        and bool(set(words[1:4]) & LISTICLE_WORDS)
    )

    # Question words and question marks.
    features["has_question_word"] = int(bool(word_set & QUESTION_WORDS))
    features["has_question_mark"] = int("?" in text)

    # Second-person address.
    features["has_second_person"] = int(bool(word_set & SECOND_PERSON))
    features["second_person_count"] = sum(1 for w in words if w in SECOND_PERSON)

    # Known clickbait phrases.
    phrase_hits = sum(1 for p in CLICKBAIT_PHRASES if p in lowered)
    features["has_clickbait_phrase"] = int(phrase_hits > 0)
    features["clickbait_phrase_count"] = phrase_hits

    # Punctuation / casing style.
    features["exclamation_count"] = text.count("!")
    features["has_exclamation"] = int("!" in text)
    features["caps_word_count"] = len(_CAPS_RE.findall(text))
    features["has_caps_word"] = int(bool(_CAPS_RE.search(text)))

    # Vague demonstratives ("this", "that", ...).
    features["has_vague_demonstrative"] = int(bool(word_set & VAGUE_DEMONSTRATIVES))
    features["vague_demonstrative_count"] = sum(
        1 for w in words if w in VAGUE_DEMONSTRATIVES
    )

    # Length cues.
    features["word_count"] = len(words)
    features["is_long"] = int(len(words) > 10)
    features["is_short"] = int(len(words) <= 5)

    return features


# ---------------------------------------------------------------------------
# Built-in labelled dataset: 50 headlines, 25 clickbait / 25 not.
# ---------------------------------------------------------------------------

DATASET = [
    # --- clickbait (25) ---
    ("You Won't Believe What This Dog Did Next!", CLICKBAIT),
    ("7 Ways to Lose Weight Without Even Trying", CLICKBAIT),
    ("Shocking Truth About Your Morning Coffee Revealed", CLICKBAIT),
    ("This One Trick Will Change Your Life Forever", CLICKBAIT),
    ("10 Celebrities Who Look Completely Different Now", CLICKBAIT),
    ("Doctors Hate Him! Local Man Discovers Amazing Cure", CLICKBAIT),
    ("What Happens Next Will Blow Your Mind", CLICKBAIT),
    ("The Real Reason Your Phone Battery Dies So Fast", CLICKBAIT),
    ("15 Photos That Prove Cats Rule the World", CLICKBAIT),
    ("Why Everyone Is Talking About This Tiny Island", CLICKBAIT),
    ("She Opened the Door and You Will Never Guess What She Saw", CLICKBAIT),
    ("5 Secrets Millionaires Don't Want You to Know", CLICKBAIT),
    ("This Simple Trick Saves You Thousands Every Year!", CLICKBAIT),
    ("He Tried This Diet for 30 Days and the Results Are Insane", CLICKBAIT),
    ("The Number One Food You Should Never Eat Again", CLICKBAIT),
    ("What This Teacher Did Left the Whole Class in Tears", CLICKBAIT),
    ("12 Things Only 90s Kids Will Understand", CLICKBAIT),
    ("Unbelievable! Man Builds a House Out of Plastic Bottles", CLICKBAIT),
    ("How One Woman Turned $100 Into a Million-Dollar Business", CLICKBAIT),
    ("This Video of a Baby Elephant Will Melt Your Heart", CLICKBAIT),
    ("The Shocking Reason Airlines Don't Want You to Know This", CLICKBAIT),
    ("9 Signs You Are Smarter Than You Think", CLICKBAIT),
    ("You Need to See What Happened at the Wedding!", CLICKBAIT),
    ("Scientists Finally Reveal the Secret to Living to 100", CLICKBAIT),
    ("This $5 Product Is Going Viral for a Surprising Reason", CLICKBAIT),
    # --- not clickbait (25) ---
    ("City Council Approves Budget for Road Repairs", NOT_CLICKBAIT),
    ("Quarterly Earnings Report Shows 4% Revenue Growth", NOT_CLICKBAIT),
    ("Local Library Extends Opening Hours on Weekends", NOT_CLICKBAIT),
    ("Study Finds Regular Exercise Improves Sleep Quality", NOT_CLICKBAIT),
    ("New Bus Route Connects Downtown to Airport", NOT_CLICKBAIT),
    ("Rain Expected Across the Region on Thursday", NOT_CLICKBAIT),
    ("University Announces Scholarships for Engineering Students", NOT_CLICKBAIT),
    ("Central Bank Holds Interest Rates Steady at 5%", NOT_CLICKBAIT),
    ("Museum Opens Exhibition on Ancient Roman Artifacts", NOT_CLICKBAIT),
    ("Farmers Report Higher Wheat Yields This Season", NOT_CLICKBAIT),
    ("Health Department Issues Guidance on Seasonal Flu Vaccines", NOT_CLICKBAIT),
    ("National Team Wins Series Against Visiting Side", NOT_CLICKBAIT),
    ("Court Rules in Favor of Tenants in Housing Dispute", NOT_CLICKBAIT),
    ("Tech Company Opens New Office in Lahore", NOT_CLICKBAIT),
    ("Annual Book Fair Returns to the City Convention Center", NOT_CLICKBAIT),
    ("Water Authority Completes Pipeline Maintenance Ahead of Schedule", NOT_CLICKBAIT),
    ("Research Team Publishes Findings on Coral Reef Recovery", NOT_CLICKBAIT),
    ("School Board Adopts Revised Curriculum for Mathematics", NOT_CLICKBAIT),
    ("Airport Expands Terminal to Handle Increased Passenger Traffic", NOT_CLICKBAIT),
    ("Energy Ministry Announces Plan to Expand Solar Capacity", NOT_CLICKBAIT),
    ("Hospital Introduces New Wing for Pediatric Care", NOT_CLICKBAIT),
    ("Police Arrest Three Suspects in Downtown Robbery Case", NOT_CLICKBAIT),
    ("Stock Market Closes Higher on Strong Manufacturing Data", NOT_CLICKBAIT),
    ("Weather Service Warns of Fog on Northern Motorways", NOT_CLICKBAIT),
    ("Ministry Launches Online Portal for Tax Filing", NOT_CLICKBAIT),
]


def split_dataset(seed=42, test_fraction=0.2):
    """Deterministic stratified-ish split of DATASET.

    Shuffles a copy of DATASET with the given seed and splits it into
    (train, test). With the defaults: 40 train / 10 test.
    """
    items = list(DATASET)
    random.Random(seed).shuffle(items)
    n_test = int(round(len(items) * test_fraction))
    test = items[:n_test]
    train = items[n_test:]
    return train, test


# ---------------------------------------------------------------------------
# Multinomial Naive Bayes over feature counts
# ---------------------------------------------------------------------------

class ClickbaitDetector:
    """Multinomial Naive Bayes clickbait classifier over feature counts.

    Features are the counts returned by :func:`extract_features`; each
    count is treated as that many occurrences of the feature "token".
    Laplace smoothing (``alpha``) keeps unseen feature/label pairs at a
    small non-zero probability.
    """

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive, got %r" % (alpha,))
        self.alpha = alpha
        self._feature_names = None
        self._log_prior = {}
        self._log_likelihood = {}
        self._labels = list(LABELS)

    # -- training ------------------------------------------------------
    def fit(self, headlines, labels):
        """Train on parallel lists of headlines and labels."""
        if len(headlines) != len(labels):
            raise ValueError(
                "headlines and labels must have the same length "
                "(%d != %d)" % (len(headlines), len(labels))
            )
        if not headlines:
            raise ValueError("cannot train on an empty dataset")

        feature_rows = [extract_features(h) for h in headlines]
        self._feature_names = sorted(feature_rows[0].keys())
        counts = {label: Counter() for label in LABELS}
        totals = {label: 0 for label in LABELS}
        doc_counts = Counter(labels)

        for row, label in zip(feature_rows, labels):
            if label not in LABELS:
                raise ValueError("unknown label %r (expected %r)" % (label, LABELS))
            for name in self._feature_names:
                c = row.get(name, 0)
                counts[label][name] += c
                totals[label] += c

        n_docs = len(labels)
        vocab = len(self._feature_names)
        self._log_prior = {
            label: math.log(doc_counts[label] / n_docs) for label in LABELS
        }
        self._log_likelihood = {}
        for label in LABELS:
            denom = totals[label] + self.alpha * vocab
            self._log_likelihood[label] = {
                name: math.log((counts[label][name] + self.alpha) / denom)
                for name in self._feature_names
            }
        return self

    # -- inference -----------------------------------------------------
    def _log_posteriors(self, headline):
        features = extract_features(headline)
        scores = {}
        for label in LABELS:
            score = self._log_prior[label]
            ll = self._log_likelihood[label]
            for name, count in features.items():
                if count:
                    score += count * ll[name]
            scores[label] = score
        return scores

    def predict_proba(self, headline):
        """Return ``{"clickbait": p, "not_clickbait": 1 - p}`` for a headline."""
        if not self._log_likelihood:
            raise ValueError("model is not trained yet — call fit() first")
        scores = self._log_posteriors(headline)
        top = max(scores.values())
        exps = {label: math.exp(s - top) for label, s in scores.items()}
        total = sum(exps.values())
        return {label: exps[label] / total for label in LABELS}

    def predict(self, headline):
        """Return "clickbait" or "not_clickbait" for a headline."""
        probs = self.predict_proba(headline)
        return max(probs, key=probs.get)

    # -- evaluation ----------------------------------------------------
    def evaluate(self, headlines, labels):
        """Return accuracy, precision, recall (clickbait = positive class)."""
        if len(headlines) != len(labels):
            raise ValueError("headlines and labels must have the same length")
        tp = fp = fn = tn = 0
        for headline, true in zip(headlines, labels):
            pred = self.predict(headline)
            if pred == CLICKBAIT and true == CLICKBAIT:
                tp += 1
            elif pred == CLICKBAIT and true == NOT_CLICKBAIT:
                fp += 1
            elif pred == NOT_CLICKBAIT and true == CLICKBAIT:
                fn += 1
            else:
                tn += 1
        n = len(labels)
        accuracy = (tp + tn) / n if n else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "n": n,
        }


# ---------------------------------------------------------------------------
# Convenience module-level API (uses one default trained model)
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = None


def train(headlines=None, labels=None, alpha=1.0):
    """Train and return a ClickbaitDetector.

    With no arguments, trains on the built-in training split of DATASET.
    """
    if headlines is None or labels is None:
        train_set, _ = split_dataset()
        headlines = [h for h, _ in train_set]
        labels = [y for _, y in train_set]
    model = ClickbaitDetector(alpha=alpha)
    model.fit(headlines, labels)
    return model


def _default_model():
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = train()
    return _DEFAULT_MODEL


def predict(headline, model=None):
    """Classify a headline as "clickbait" or "not_clickbait"."""
    return (model or _default_model()).predict(headline)


def predict_proba(headline, model=None):
    """Return {"clickbait": p, "not_clickbait": 1-p} for a headline."""
    return (model or _default_model()).predict_proba(headline)


def evaluate(model=None, test_set=None):
    """Evaluate a model on the held-out test split; returns metrics dict."""
    model = model or _default_model()
    if test_set is None:
        _, test_set = split_dataset()
    headlines = [h for h, _ in test_set]
    labels = [y for _, y in test_set]
    return model.evaluate(headlines, labels)


if __name__ == "__main__":
    metrics = evaluate()
    print("Held-out metrics:", metrics)
