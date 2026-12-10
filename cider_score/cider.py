"""CIDEr caption-evaluation metric (TF-IDF n-gram cosine).

For each n-gram order n = 1..4 the candidate caption and each
reference caption become TF-IDF vectors (term count times a smoothed
inverse document frequency, ``log((N+1)/(df+1)) + 1``, where document
frequencies come from the reference corpus).  The score is the mean
cosine similarity over references and over the n-gram orders the
candidate actually has (so a short identical caption still scores
1.0), giving a value in [0, 1] rather than original CIDEr's x10
scale.  Text is lower-cased and tokenised to alphanumeric words;
token sequences are also accepted.
"""

import math
import re
from collections import Counter

__all__ = ["cider", "corpus_cider", "document_frequencies", "tokenize"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lower-case alphanumeric tokens (str) or lower-cased token list."""
    if isinstance(text, str):
        return _TOKEN_RE.findall(text.lower())
    try:
        tokens = list(text)
    except TypeError:
        raise TypeError("text must be a string or a sequence of tokens")
    for tok in tokens:
        if not isinstance(tok, str):
            raise TypeError("every token must be a string")
    return [tok.lower() for tok in tokens]


def _check_n_max(n_max):
    if isinstance(n_max, bool) or not isinstance(n_max, int):
        raise TypeError("n_max must be an integer")
    if n_max < 1:
        raise ValueError(f"n_max must be at least 1, got {n_max}")
    return n_max


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n])
                   for i in range(len(tokens) - n + 1))


def _prepare_references(references):
    if isinstance(references, str):
        raise TypeError("references must be a sequence of captions, "
                        "not a single string")
    refs = [tokenize(ref) for ref in references]
    if not refs:
        raise ValueError("references must not be empty")
    for ref in refs:
        if not ref:
            raise ValueError("every reference must contain at least one token")
    return refs


def document_frequencies(reference_corpus, n_max=4):
    """Document frequencies of n-grams over a reference corpus.

    *reference_corpus* is a sequence of reference sets (one per item,
    each a sequence of captions); every caption counts as one
    document.  Returns ``(df, num_documents)`` where ``df`` maps
    ``(n, ngram)`` to the number of captions containing it.
    """
    _check_n_max(n_max)
    df = Counter()
    num_documents = 0
    for references in reference_corpus:
        for ref in _prepare_references(references):
            num_documents += 1
            for n in range(1, n_max + 1):
                for gram in _ngrams(ref, n):
                    df[(n, gram)] += 1
    if num_documents == 0:
        raise ValueError("reference_corpus must not be empty")
    return df, num_documents


def _tfidf_vector(tokens, n, df, num_documents):
    vector = {}
    for gram, count in _ngrams(tokens, n).items():
        idf = math.log((num_documents + 1) / (df.get((n, gram), 0) + 1)) + 1
        vector[gram] = count * idf
    return vector


def _cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(gram, 0.0) for gram, value in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b)


def _cider_tokens(candidate, refs, df, num_documents, n_max):
    orders = range(1, min(n_max, len(candidate)) + 1)
    total = 0.0
    for ref in refs:
        for n in orders:
            total += _cosine(_tfidf_vector(candidate, n, df, num_documents),
                             _tfidf_vector(ref, n, df, num_documents))
    return total / (len(refs) * len(list(orders)))


def cider(candidate, references, n_max=4, df=None, num_documents=None):
    """CIDEr score of one *candidate* against its *references*, in [0, 1].

    Without ``df``/``num_documents`` the document frequencies are
    computed from *references* alone; pass them (from
    :func:`document_frequencies`) to score against corpus-wide IDF.
    """
    _check_n_max(n_max)
    cand = tokenize(candidate)
    if not cand:
        raise ValueError("candidate must contain at least one token")
    refs = _prepare_references(references)
    if (df is None) != (num_documents is None):
        raise ValueError("df and num_documents must be given together")
    if df is None:
        df, num_documents = document_frequencies([references], n_max)
    elif num_documents < 1:
        raise ValueError("num_documents must be at least 1")
    return _cider_tokens(cand, refs, df, num_documents, n_max)


def corpus_cider(candidates, references_list, n_max=4):
    """Mean CIDEr over a corpus, with IDF from all references.

    *candidates* and *references_list* are parallel sequences; each
    entry of *references_list* is that candidate's reference captions.
    """
    _check_n_max(n_max)
    candidates = list(candidates)
    references_list = list(references_list)
    if not candidates:
        raise ValueError("candidates must not be empty")
    if len(candidates) != len(references_list):
        raise ValueError(
            f"candidates and references_list must have equal length, got "
            f"{len(candidates)} and {len(references_list)}")
    df, num_documents = document_frequencies(references_list, n_max)
    scores = [cider(cand, refs, n_max, df, num_documents)
              for cand, refs in zip(candidates, references_list)]
    return sum(scores) / len(scores)
