"""Lexical diversity measures for a text.

Raw type-token ratio (TTR) shrinks as a text grows, so this module also
implements length-robust alternatives used in corpus linguistics:

- **MTLD** (McCarthy & Jarvis): mean length of sequential word strings
  that maintain a TTR of at least 0.72, averaged over forward and
  backward passes.  Higher = more diverse.
- **vocd-D**: fits the theoretical TTR curve
  ``TTR(N) = (D/N) * (sqrt(1 + 2N/D) - 1)`` to TTRs of randomly sampled
  token windows of several sizes; D is chosen by grid search.  Higher =
  more diverse.  Sampling is seeded, so results are deterministic.
- **Yule's K**: ``10^4 * (S2 - S1) / S1^2`` with S1 = token count and
  S2 = sum of squared type frequencies.  Higher = *less* diverse
  (more repetition).
- **Herdan's C**: ``log(types) / log(tokens)``, in [0, 1].
"""

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

MTLD_THRESHOLD = 0.72


def tokenize(text):
    """Lowercase *text* and return its word tokens."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no alphabetic words")
    return tokens


def _tokens_of(text, min_tokens=1):
    if isinstance(text, (list, tuple)):
        tokens = [str(t).lower() for t in text]
        if any(not t for t in tokens):
            raise ValueError("token list must contain non-empty tokens")
    else:
        tokens = tokenize(text)
    if len(tokens) < min_tokens:
        raise ValueError(
            f"need at least {min_tokens} tokens, got {len(tokens)}")
    return tokens


def type_token_ratio(text):
    """Types / tokens, in (0, 1].  1 means every word is unique."""
    tokens = _tokens_of(text)
    return len(set(tokens)) / len(tokens)


def _mtld_one_direction(tokens, threshold):
    factors = 0.0
    types = set()
    count = 0
    for token in tokens:
        types.add(token)
        count += 1
        if len(types) / count <= threshold:
            factors += 1
            types = set()
            count = 0
    if count > 0:
        # Partial factor: how far the leftover string's TTR has fallen
        # from 1.0 towards the threshold.
        leftover_ttr = len(types) / count
        factors += (1.0 - leftover_ttr) / (1.0 - threshold)
    if factors == 0:
        # Every word unique: diversity is at least the text length.
        return float(len(tokens))
    return len(tokens) / factors


def mtld(text, threshold=MTLD_THRESHOLD):
    """MTLD score: mean factor length at the given TTR threshold."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1 (exclusive)")
    tokens = _tokens_of(text, min_tokens=2)
    forward = _mtld_one_direction(tokens, threshold)
    backward = _mtld_one_direction(tokens[::-1], threshold)
    return (forward + backward) / 2


def _vocd_curve(sample_size, d):
    return (d / sample_size) * (math.sqrt(1 + 2 * sample_size / d) - 1)


def vocd_d(text, trials=100, seed=42):
    """vocd-style D estimated from sampled-window TTRs (seeded).

    For each of several window sizes, *trials* random windows are drawn
    without replacement and their mean TTR recorded; D is the value whose
    theoretical curve best matches those means (least squares over a
    log-spaced grid).
    """
    if not isinstance(trials, int) or isinstance(trials, bool) \
            or trials < 1:
        raise ValueError("trials must be a positive integer")
    tokens = _tokens_of(text, min_tokens=10)
    n = len(tokens)
    if n >= 50:
        sizes = list(range(35, 51))
    else:
        low = max(5, n // 4)
        sizes = list(range(low, n + 1, max(1, (n - low) // 8)))

    rng = np.random.default_rng(seed)
    token_array = np.array(tokens, dtype=object)
    observed = []
    for size in sizes:
        ttrs = []
        for _ in range(trials):
            window = rng.choice(token_array, size=size, replace=False)
            ttrs.append(len(set(window.tolist())) / size)
        observed.append(float(np.mean(ttrs)))

    best_d, best_error = None, math.inf
    for d in np.concatenate([
            np.linspace(1, 20, 191), np.linspace(20.5, 200, 360)]):
        error = sum((_vocd_curve(size, d) - obs) ** 2
                    for size, obs in zip(sizes, observed))
        if error < best_error:
            best_d, best_error = float(d), error
    return best_d


def yules_k(text):
    """Yule's K characteristic; higher means more repetition."""
    tokens = _tokens_of(text)
    counts = Counter(tokens)
    s1 = len(tokens)
    s2 = sum(freq * freq for freq in counts.values())
    return 1e4 * (s2 - s1) / (s1 * s1)


def herdans_c(text):
    """Herdan's C = log(types) / log(tokens), in [0, 1]."""
    tokens = _tokens_of(text, min_tokens=2)
    return math.log(len(set(tokens))) / math.log(len(tokens))


def analyze_lexical_diversity(text, seed=42):
    """All measures in one dict.  Needs at least 10 tokens (for vocd-D)."""
    tokens = _tokens_of(text, min_tokens=10)
    counts = Counter(tokens)
    return {
        "tokens": len(tokens),
        "types": len(counts),
        "ttr": len(counts) / len(tokens),
        "root_ttr": len(counts) / math.sqrt(len(tokens)),
        "mtld": mtld(tokens),
        "vocd_d": vocd_d(tokens, seed=seed),
        "yules_k": yules_k(tokens),
        "herdans_c": herdans_c(tokens),
        "hapax_count": sum(1 for f in counts.values() if f == 1),
    }
