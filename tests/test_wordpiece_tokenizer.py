"""Tests for wordpiece_tokenizer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from wordpiece_tokenizer.wordpiece_tokenizer import (
    SPECIAL_TOKENS, WordPieceTokenizer, basic_tokenize)

CORPUS = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "cats and dogs are animals",
    "the animals are running and jumping",
    "running cats jump over sleeping dogs",
    "she sells sea shells by the sea shore",
    "tokenization splits words into subword tokens",
    "subword tokenizers handle unknown words gracefully",
] * 20


@pytest.fixture(scope="module")
def tokenizer():
    return WordPieceTokenizer.train(CORPUS, vocab_size=120)


def test_vocab_size_and_specials(tokenizer):
    assert len(tokenizer) == 120
    for token in SPECIAL_TOKENS:
        assert token in tokenizer
    assert tokenizer.vocab["[PAD]"] == 0
    assert tokenizer.vocab["[UNK]"] == 1


def test_merges_recorded(tokenizer):
    assert tokenizer.merges
    for pair, merged in tokenizer.merges:
        assert merged in tokenizer
        assert not merged.startswith("##") or pair[0].startswith("##")


def test_tokenize_known_words(tokenizer):
    tokens = tokenizer.tokenize("the cats are running")
    assert tokens[0] == "the"
    assert "[UNK]" not in tokens
    # Continuation pieces carry the ## prefix, first piece does not.
    assert not tokens[0].startswith("##")


def test_detokenize_round_trip(tokenizer):
    text = "the cats are running"
    assert tokenizer.detokenize(tokenizer.tokenize(text)) == text


def test_encode_decode_round_trip(tokenizer):
    text = "she sells sea shells"
    ids = tokenizer.encode(text)
    assert all(isinstance(i, int) for i in ids)
    assert tokenizer.decode(ids) == text


def test_unknown_word_becomes_unk(tokenizer):
    assert tokenizer.tokenize("xyzzy") == ["[UNK]"]
    assert tokenizer.encode("xyzzy") == [tokenizer.vocab["[UNK]"]]


def test_lowercasing(tokenizer):
    assert tokenizer.tokenize("THE Cats") == tokenizer.tokenize("the cats")


def test_punctuation_split(tokenizer):
    assert basic_tokenize("Hello, world!") == ["hello", ",", "world", "!"]
    # The training corpus has no comma, so it encodes as [UNK]...
    assert tokenizer.tokenize("the cat, the dog")[2] == "[UNK]"
    # ...but a corpus containing punctuation keeps it as its own token.
    tok = WordPieceTokenizer.train(["hello, world! hello, there!"] * 10,
                                   vocab_size=40)
    assert "," in tok.tokenize("hello, world")


def test_long_word_becomes_unk():
    tok = WordPieceTokenizer.train(CORPUS, vocab_size=80,
                                   max_word_chars=5)
    assert tok.tokenize_word("tokenization") == ["[UNK]"]
    assert tok.tokenize_word("cat") != ["[UNK]"]


def test_train_from_single_string():
    tok = WordPieceTokenizer.train("hello world hello there", vocab_size=40)
    assert tok.detokenize(tok.tokenize("hello world")) == "hello world"


def test_case_sensitive_training():
    tok = WordPieceTokenizer.train(["Hello hello HELLO"] * 10,
                                   vocab_size=40, lowercase=False)
    assert tok.tokenize("Hello") != ["[UNK]"]
    assert "H" in tok and "h" in tok


def test_hand_built_vocab():
    vocab = {"[PAD]": 0, "[UNK]": 1, "un": 2, "##believ": 3,
             "##able": 4, "believe": 5}
    tok = WordPieceTokenizer(vocab)
    assert tok.tokenize("unbelievable") == ["un", "##believ", "##able"]
    assert tok.decode([2, 3, 4]) == "unbelievable"
    assert tok.tokenize("zzz") == ["[UNK]"]


def test_greedy_longest_match():
    vocab = {"[PAD]": 0, "[UNK]": 1, "a": 2, "##b": 3, "ab": 4, "##c": 5}
    tok = WordPieceTokenizer(vocab)
    # Longest first piece wins: "ab" not "a" + "##b".
    assert tok.tokenize_word("abc") == ["ab", "##c"]


def test_detokenize_validation():
    with pytest.raises(ValueError):
        WordPieceTokenizer.detokenize(["##orphan"])
    with pytest.raises(TypeError):
        WordPieceTokenizer.detokenize([42])
    assert WordPieceTokenizer.detokenize([]) == ""


def test_training_validation():
    with pytest.raises(ValueError):
        WordPieceTokenizer.train([], vocab_size=100)
    with pytest.raises(ValueError):
        WordPieceTokenizer.train(["   "], vocab_size=100)
    with pytest.raises(ValueError):
        WordPieceTokenizer.train(CORPUS, vocab_size=5)
    with pytest.raises(ValueError):
        WordPieceTokenizer.train(CORPUS, vocab_size=10)  # < chars needed
    with pytest.raises(TypeError):
        WordPieceTokenizer.train(CORPUS, vocab_size="big")
    with pytest.raises(TypeError):
        WordPieceTokenizer.train([123], vocab_size=100)


def test_vocab_and_decode_validation(tokenizer):
    with pytest.raises(ValueError):
        WordPieceTokenizer({"a": 0, "b": 0})       # duplicate ids
    with pytest.raises(ValueError):
        WordPieceTokenizer({})
    with pytest.raises(ValueError):
        tokenizer.decode([99999])
    with pytest.raises(TypeError):
        tokenizer.decode(["1"])
    with pytest.raises(TypeError):
        tokenizer.tokenize(123)
    with pytest.raises(ValueError):
        WordPieceTokenizer().tokenize("hello")     # untrained
