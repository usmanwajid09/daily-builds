"""WordPiece tokenizer training and encoding (BERT-style).

Training starts from single characters (continuation characters get
a ``##`` prefix) and repeatedly merges the adjacent pair whose
likelihood score ``freq(pair) / (freq(a) * freq(b))`` is highest.
That score favours pairs that occur together far more often than
chance, unlike plain frequency (BPE), so it glues morpheme-like
units together first.  Merging stops at the requested vocabulary
size or when no pair remains.

Encoding is greedy longest-match-first within each word: take the
longest vocabulary piece starting at the current position (with
``##`` for non-initial pieces).  If any position has no match, the
whole word becomes ``[UNK]``, as in BERT.  Standard library only.
"""

from __future__ import annotations

import re
from collections import Counter

SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
UNK_TOKEN = "[UNK]"
_WORD_OR_PUNCT = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def basic_tokenize(text, lowercase=True):
    """Split text into words and single punctuation marks."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if lowercase:
        text = text.lower()
    return _WORD_OR_PUNCT.findall(text)


class WordPieceTokenizer:
    """A trained (or hand-built) WordPiece vocabulary.

    Use :meth:`train` on a corpus, or pass an existing ``vocab``
    mapping of token -> id.  ``max_word_chars`` caps word length;
    longer words encode as ``[UNK]``.
    """

    def __init__(self, vocab=None, lowercase=True, max_word_chars=100):
        if isinstance(max_word_chars, bool) or \
                not isinstance(max_word_chars, int):
            raise TypeError("max_word_chars must be an int")
        if max_word_chars < 1:
            raise ValueError(
                f"max_word_chars must be positive, got {max_word_chars}")
        self.lowercase = bool(lowercase)
        self.max_word_chars = max_word_chars
        self.vocab = {}
        self.merges = []
        if vocab is not None:
            if not isinstance(vocab, dict) or not vocab:
                raise ValueError("vocab must be a non-empty dict")
            for token, index in vocab.items():
                if not isinstance(token, str) or not token:
                    raise ValueError(f"vocab token must be str, got {token!r}")
                if isinstance(index, bool) or not isinstance(index, int) \
                        or index < 0:
                    raise ValueError(
                        f"vocab id for {token!r} must be a non-negative "
                        f"int, got {index!r}")
            if len(set(vocab.values())) != len(vocab):
                raise ValueError("vocab ids must be unique")
            self.vocab = dict(vocab)
        self._id_to_token = {i: t for t, i in self.vocab.items()}

    # -- training -----------------------------------------------------

    @classmethod
    def train(cls, corpus, vocab_size=1000, lowercase=True,
              max_word_chars=100):
        """Train a tokenizer on a string or iterable of strings."""
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an int")
        if vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must exceed the {len(SPECIAL_TOKENS)} "
                f"special tokens, got {vocab_size}")
        if isinstance(corpus, str):
            corpus = [corpus]
        try:
            documents = list(corpus)
        except TypeError:
            raise TypeError(
                "corpus must be a string or iterable of strings") from None
        word_counts = Counter()
        for document in documents:
            if not isinstance(document, str):
                raise TypeError(
                    f"corpus items must be str, got "
                    f"{type(document).__name__}")
            word_counts.update(basic_tokenize(document, lowercase))
        if not word_counts:
            raise ValueError("corpus contains no words to train on")

        splits = {
            word: [word[0]] + ["##" + ch for ch in word[1:]]
            for word in word_counts
        }
        vocab = {token: i for i, token in enumerate(SPECIAL_TOKENS)}
        for pieces in splits.values():
            for piece in pieces:
                if piece not in vocab:
                    vocab[piece] = len(vocab)
        if vocab_size < len(vocab):
            raise ValueError(
                f"vocab_size {vocab_size} is smaller than the "
                f"{len(vocab)} special + character tokens required")

        merges = []
        while len(vocab) < vocab_size:
            pair_counts = Counter()
            piece_counts = Counter()
            for word, pieces in splits.items():
                count = word_counts[word]
                for piece in pieces:
                    piece_counts[piece] += count
                for pair in zip(pieces, pieces[1:]):
                    pair_counts[pair] += count
            if not pair_counts:
                break

            def score(pair):
                a, b = pair
                return (pair_counts[pair] /
                        (piece_counts[a] * piece_counts[b]),
                        pair_counts[pair])

            best = max(sorted(pair_counts), key=score)
            merged = best[0] + best[1].removeprefix("##")
            merges.append((best, merged))
            if merged not in vocab:
                vocab[merged] = len(vocab)
            for word, pieces in splits.items():
                new_pieces = []
                i = 0
                while i < len(pieces):
                    if i < len(pieces) - 1 and \
                            (pieces[i], pieces[i + 1]) == best:
                        new_pieces.append(merged)
                        i += 2
                    else:
                        new_pieces.append(pieces[i])
                        i += 1
                splits[word] = new_pieces

        tokenizer = cls(vocab, lowercase=lowercase,
                        max_word_chars=max_word_chars)
        tokenizer.merges = merges
        return tokenizer

    # -- encoding -----------------------------------------------------

    def _require_vocab(self):
        if not self.vocab:
            raise ValueError("tokenizer has no vocabulary; train it first")

    def tokenize_word(self, word):
        """WordPiece-tokenize one word; [UNK] if it cannot be covered."""
        self._require_vocab()
        if not isinstance(word, str):
            raise TypeError(f"word must be str, got {type(word).__name__}")
        if self.lowercase:
            word = word.lower()
        if not word:
            return []
        if len(word) > self.max_word_chars:
            return [UNK_TOKEN]
        pieces = []
        start = 0
        while start < len(word):
            end = len(word)
            current = None
            while start < end:
                candidate = word[start:end]
                if start > 0:
                    candidate = "##" + candidate
                if candidate in self.vocab:
                    current = candidate
                    break
                end -= 1
            if current is None:
                return [UNK_TOKEN]
            pieces.append(current)
            start = end
        return pieces

    def tokenize(self, text):
        """Tokenize text into WordPiece tokens (with ## continuations)."""
        self._require_vocab()
        tokens = []
        for word in basic_tokenize(text, self.lowercase):
            tokens.extend(self.tokenize_word(word))
        return tokens

    def encode(self, text):
        """Tokenize text and map tokens to vocabulary ids."""
        return [self.vocab[token] for token in self.tokenize(text)]

    def decode(self, ids):
        """Map ids back to text (special tokens are kept as-is)."""
        self._require_vocab()
        tokens = []
        for index in ids:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError(f"ids must be ints, got {index!r}")
            if index not in self._id_to_token:
                raise ValueError(f"unknown token id {index}")
            tokens.append(self._id_to_token[index])
        return self.detokenize(tokens)

    @staticmethod
    def detokenize(tokens):
        """Join WordPiece tokens back into text; ## pieces attach."""
        words = []
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError(f"tokens must be str, got {token!r}")
            if token.startswith("##"):
                if not words:
                    raise ValueError(
                        f"continuation token {token!r} has no preceding "
                        "token to attach to")
                words[-1] += token[2:]
            else:
                words.append(token)
        return " ".join(words)

    def __len__(self):
        return len(self.vocab)

    def __contains__(self, token):
        return token in self.vocab
