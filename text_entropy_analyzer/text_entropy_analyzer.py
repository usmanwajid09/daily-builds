"""Shannon entropy analysis for text (stdlib only).

Entropy measures unpredictability: a text of one repeated symbol has
0 bits/symbol, while a text using ``k`` symbols equally often has the
maximum ``log2(k)`` bits/symbol.  Perplexity (``2 ** H``) is the
effective alphabet size, and redundancy (``1 - H / H_max``) says how
much of that maximum is unused -- i.e. how compressible / predictable
the symbol distribution is.
"""

import math
import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9']+")


def _validate_text(text, *, need_words=False):
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not text:
        raise ValueError("text must not be empty")
    if need_words and not tokenize_words(text):
        raise ValueError("text must contain at least one word (letters/digits)")
    return text


def _validate_base(base):
    if isinstance(base, bool) or not isinstance(base, (int, float)):
        raise ValueError(f"base must be a number, got {type(base).__name__}")
    if base <= 0 or base == 1:
        raise ValueError(f"base must be positive and != 1, got {base}")
    return float(base)


def tokenize_words(text):
    """Lower-cased word tokens (letters, digits, internal apostrophes)."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    return _WORD_RE.findall(text.lower())


def entropy_from_counts(counts, base=2):
    """Shannon entropy of a distribution given as symbol counts."""
    base = _validate_base(base)
    counts = list(counts)
    if not counts:
        raise ValueError("counts must not be empty")
    for c in counts:
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            raise ValueError(f"each count must be a number, got {c!r}")
        if c < 0:
            raise ValueError(f"counts must be non-negative, got {c}")
    total = sum(counts)
    if total <= 0:
        raise ValueError("counts must sum to a positive total")
    log = math.log
    result = -sum((c / total) * (log(c / total) / log(base))
                  for c in counts if c > 0)
    return result + 0.0  # normalise -0.0 to 0.0


def char_entropy(text, base=2, ignore_case=False):
    """Entropy (bits/char by default) of the character distribution."""
    _validate_text(text)
    symbols = text.lower() if ignore_case else text
    return entropy_from_counts(Counter(symbols).values(), base=base)


def word_entropy(text, base=2):
    """Entropy (bits/word by default) of the word distribution."""
    _validate_text(text, need_words=True)
    return entropy_from_counts(Counter(tokenize_words(text)).values(),
                               base=base)


def max_entropy(num_symbols, base=2):
    """Entropy of a uniform distribution over ``num_symbols`` symbols."""
    base = _validate_base(base)
    if isinstance(num_symbols, bool) or not isinstance(num_symbols, int):
        raise ValueError(
            f"num_symbols must be an integer, got {type(num_symbols).__name__}")
    if num_symbols < 1:
        raise ValueError(f"num_symbols must be >= 1, got {num_symbols}")
    return math.log(num_symbols) / math.log(base)


def perplexity_from_entropy(entropy, base=2):
    """Perplexity ``base ** entropy``: the effective alphabet size."""
    base = _validate_base(base)
    if isinstance(entropy, bool) or not isinstance(entropy, (int, float)):
        raise ValueError(
            f"entropy must be a number, got {type(entropy).__name__}")
    if entropy < 0:
        raise ValueError(f"entropy must be non-negative, got {entropy}")
    return base ** entropy


def char_perplexity(text, ignore_case=False):
    """Effective alphabet size of the text's characters."""
    return perplexity_from_entropy(
        char_entropy(text, ignore_case=ignore_case))


def word_perplexity(text):
    """Effective vocabulary size of the text's words."""
    return perplexity_from_entropy(word_entropy(text))


def redundancy(text, level="char"):
    """Fraction of maximum entropy unused, in [0, 1].

    0 means symbols are used uniformly; values near 1 mean a few
    symbols dominate.  A single distinct symbol is fully redundant
    (redundancy 1.0), since its maximum entropy is 0.
    """
    if level not in ("char", "word"):
        raise ValueError(f"level must be 'char' or 'word', got {level!r}")
    if level == "char":
        _validate_text(text)
        counts = Counter(text)
    else:
        _validate_text(text, need_words=True)
        counts = Counter(tokenize_words(text))
    h_max = max_entropy(len(counts))
    if h_max == 0:
        return 1.0
    return 1.0 - entropy_from_counts(counts.values()) / h_max


def analyze_text(text):
    """Full entropy profile of one text as a dict."""
    _validate_text(text, need_words=True)
    chars = Counter(text)
    words = Counter(tokenize_words(text))
    c_h = entropy_from_counts(chars.values())
    w_h = entropy_from_counts(words.values())
    return {
        "length_chars": len(text),
        "distinct_chars": len(chars),
        "char_entropy": c_h,
        "char_max_entropy": max_entropy(len(chars)),
        "char_perplexity": perplexity_from_entropy(c_h),
        "char_redundancy": redundancy(text, "char"),
        "length_words": sum(words.values()),
        "distinct_words": len(words),
        "word_entropy": w_h,
        "word_max_entropy": max_entropy(len(words)),
        "word_perplexity": perplexity_from_entropy(w_h),
        "word_redundancy": redundancy(text, "word"),
        "most_common_char": chars.most_common(1)[0],
        "most_common_word": words.most_common(1)[0],
    }


def compare_texts(texts):
    """Analyse several texts, sorted by character entropy descending.

    ``texts`` is a dict of name -> text or a list of texts (named
    ``text_1``, ``text_2``, ...).  Returns a list of dicts, each the
    :func:`analyze_text` profile plus a ``name`` key.
    """
    if isinstance(texts, dict):
        items = list(texts.items())
    elif isinstance(texts, (list, tuple)):
        items = [(f"text_{i + 1}", t) for i, t in enumerate(texts)]
    else:
        raise ValueError(
            "texts must be a dict of name -> text or a list of texts, "
            f"got {type(texts).__name__}")
    if not items:
        raise ValueError("texts must contain at least one text")
    results = []
    for name, text in items:
        if not isinstance(name, str) or not name:
            raise ValueError(f"text name must be a non-empty string, got {name!r}")
        profile = analyze_text(text)
        profile["name"] = name
        results.append(profile)
    results.sort(key=lambda r: r["char_entropy"], reverse=True)
    return results
