"""Tests for cky_parser.cky."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from cky_parser.cky import EXAMPLE_GRAMMAR, CKYParser, format_tree


def make():
    return CKYParser(EXAMPLE_GRAMMAR, start="S")


def test_recognize_grammatical():
    assert make().recognize("the dog saw the cat")
    assert make().recognize(["a", "cat", "chased", "the", "dog"])


def test_recognize_ungrammatical():
    p = make()
    assert not p.recognize("dog the saw")
    assert not p.recognize("the dog the cat")
    assert not p.recognize("the elephant saw the cat")


def test_single_parse_tree():
    trees = make().parse("the dog saw the cat")
    assert len(trees) == 1
    assert trees[0][0] == "S"
    assert format_tree(trees[0]) == (
        "(S (NP (Det the) (N dog)) (VP (V saw) (NP (Det the) (N cat))))")


def test_pp_attachment_ambiguity():
    p = make()
    sentence = "the dog saw the cat in the park"
    assert p.count_parses(sentence) == 2
    assert len(p.parse(sentence)) == 2


def test_count_matches_enumeration():
    p = make()
    for s in ("the dog saw the cat", "the dog saw the cat in the park",
              "dog the saw"):
        assert p.count_parses(s) == len(p.parse(s))


def test_no_parse_returns_empty():
    assert make().parse("dog the saw") == []
    assert make().count_parses("dog the saw") == 0


def test_max_parses_caps_enumeration():
    p = make()
    assert len(p.parse("the dog saw the cat in the park", max_parses=1)) == 1
    with pytest.raises(ValueError):
        p.parse("the dog saw the cat", max_parses=0)


def test_custom_grammar():
    # a^n b^n-style CNF grammar fragment: S -> A B, A -> a, B -> b
    p = CKYParser({"S": [("A", "B")], "A": ["a"], "B": ["b"]})
    assert p.recognize("a b")
    assert not p.recognize("b a")
    assert p.parse("a b") == [("S", ("A", "a"), ("B", "b"))]


def test_ambiguous_custom_grammar_counts():
    # Catalan ambiguity: S -> S S | a  gives 2 parses for "a a a".
    p = CKYParser({"S": [("S", "S"), "a"]})
    assert p.count_parses("a a a") == 2
    assert p.count_parses("a a a a") == 5


def test_empty_sentence_rejected():
    with pytest.raises(ValueError):
        make().recognize("   ")
    with pytest.raises(ValueError):
        make().parse([])


def test_non_cnf_rejected():
    with pytest.raises(ValueError):  # unary nonterminal rule
        CKYParser({"S": [("NP",)], "NP": ["dog"]})
    with pytest.raises(ValueError):  # ternary rule
        CKYParser({"S": [("A", "B", "C")], "A": ["a"], "B": ["b"], "C": ["c"]})
    with pytest.raises(ValueError):  # unknown symbol in binary rule
        CKYParser({"S": [("A", "Z")], "A": ["a"]})


def test_bad_grammar_rejected():
    with pytest.raises(ValueError):
        CKYParser({})
    with pytest.raises(ValueError):
        CKYParser(EXAMPLE_GRAMMAR, start="X")
    with pytest.raises(ValueError):
        CKYParser({"S": []})


def test_format_tree_leaf_and_validation():
    assert format_tree("dog") == "dog"
    with pytest.raises(ValueError):
        format_tree(())
