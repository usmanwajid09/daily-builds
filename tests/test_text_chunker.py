"""Tests for text_chunker (regex-grammar noun-phrase chunker)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from text_chunker import (
    TextChunker,
    chunk,
    chunk_text,
    parse_tagged_text,
    simple_tag,
)

TAGGED = [
    ("The", "DT"), ("quick", "JJ"), ("brown", "JJ"), ("fox", "NN"),
    ("jumps", "VBZ"), ("over", "IN"), ("the", "DT"), ("lazy", "JJ"),
    ("dog", "NN"),
]


def test_finds_two_noun_phrases():
    chunks = chunk(TAGGED)
    assert [c.text for c in chunks] == ["The quick brown fox", "the lazy dog"]


def test_chunk_spans_are_correct():
    chunks = chunk(TAGGED)
    assert (chunks[0].start, chunks[0].end) == (0, 4)
    assert (chunks[1].start, chunks[1].end) == (6, 9)
    assert chunks[0].label == "NP"


def test_bare_noun_is_a_chunk():
    chunks = chunk([("Dogs", "NNS"), ("bark", "VBP")])
    assert len(chunks) == 1
    assert chunks[0].text == "Dogs"


def test_no_noun_phrase_returns_empty():
    chunks = chunk([("runs", "VBZ"), ("fast", "RB")])
    assert chunks == []


def test_chunk_text_parses_word_tag_string():
    chunks = chunk_text("The/DT quick/JJ fox/NN jumps/VBZ")
    assert [c.text for c in chunks] == ["The quick fox"]


def test_parse_tagged_text():
    assert parse_tagged_text("fox/NN jumps/VBZ") == [("fox", "NN"), ("jumps", "VBZ")]


def test_malformed_token_raises():
    with pytest.raises(ValueError, match="word/TAG"):
        parse_tagged_text("fox jumps/VBZ")


def test_custom_grammar_finds_verb_phrases():
    chunker = TextChunker({"VP": "VBZ RB?"})
    chunks = chunker.chunk(TAGGED)
    assert [c.text for c in chunks] == ["jumps"]


def test_custom_grammar_pp():
    chunker = TextChunker({"PP": "IN DT? JJ* NN+"})
    chunks = chunker.chunk(TAGGED)
    assert [c.text for c in chunks] == ["over the lazy dog"]


def test_to_tree_renders_brackets():
    chunker = TextChunker()
    tree = chunker.to_tree(TAGGED)
    assert tree == (
        "(S (NP The/DT quick/JJ brown/JJ fox/NN) jumps/VBZ "
        "over/IN (NP the/DT lazy/JJ dog/NN))"
    )


def test_chunks_never_overlap():
    chunker = TextChunker({"NP": "DT? JJ* NN+", "NP2": "JJ NN"})
    chunks = chunker.chunk(TAGGED)
    spans = sorted((c.start, c.end) for c in chunks)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 <= s2


def test_simple_tag_recognises_determiner_and_verb():
    tagged = simple_tag(["The", "cat", "jumps"])
    assert tagged[0] == ("The", "DT")
    assert tagged[2] == ("jumps", "VBZ")


def test_simple_tag_defaults_to_noun():
    assert simple_tag(["wug"])[0][1] == "NN"


def test_empty_input_raises():
    with pytest.raises(ValueError, match="non-empty list"):
        chunk([])


def test_malformed_pair_raises():
    with pytest.raises(ValueError, match=r"\(word, tag\) pair"):
        chunk([("fox",)])


def test_empty_grammar_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        TextChunker({})


def test_invalid_pattern_raises():
    with pytest.raises(ValueError, match="invalid"):
        TextChunker({"NP": "DT? ["})


def test_chunk_repr_and_equality():
    chunks = chunk(TAGGED)
    assert chunks[0] == chunks[0]
    assert "NP" in repr(chunks[0]) and "The quick brown fox" in repr(chunks[0])
