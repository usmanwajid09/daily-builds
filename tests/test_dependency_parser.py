"""Tests for the shift-reduce dependency parser (arc-standard)."""
import subprocess
import sys

import pytest

from dependency_parser.parser import (
    EXAMPLES,
    LEFT_ARC,
    RIGHT_ARC,
    SHIFT,
    Parser,
    Transition,
    is_valid_tree,
    oracle_action,
    parse,
    parse_sentence,
    to_conll,
    validate_gold_arcs,
)

CAT = ["The", "cat", "sat", "on", "the", "mat"]
CAT_GOLD = EXAMPLES["The cat sat on the mat"]
EATS = ["She", "eats", "an", "apple"]
EATS_GOLD = EXAMPLES["She eats an apple"]


# -- transitions -------------------------------------------------------

def test_shift_moves_buffer_head_onto_stack():
    p = Parser(["a", "b"])
    assert p.stack == [0] and p.buffer == [1, 2]
    p.shift()
    assert p.stack == [0, 1] and p.buffer == [2]
    assert p.transitions == [Transition(SHIFT)]


def test_left_arc_adds_arc_and_pops_dependent():
    p = Parser(["a", "b"])
    p.shift()
    p.shift()  # stack [0, 1, 2]
    p.left_arc("dep")
    assert p.arcs == {(2, 1, "dep")}
    assert p.stack == [0, 2]


def test_right_arc_adds_arc_and_pops_dependent():
    p = Parser(["a", "b"])
    p.shift()
    p.shift()  # stack [0, 1, 2]
    p.right_arc("dep")
    assert p.arcs == {(1, 2, "dep")}
    assert p.stack == [0, 1]


def test_shift_on_empty_buffer_raises():
    p = Parser(["a"])
    p.shift()
    with pytest.raises(ValueError, match="buffer is empty"):
        p.shift()


def test_left_arc_on_root_raises():
    p = Parser(["a"])
    p.shift()  # stack [0, 1]
    with pytest.raises(ValueError, match="ROOT"):
        p.left_arc("dep")


def test_arc_on_short_stack_raises():
    p = Parser(["a"])
    with pytest.raises(ValueError, match="at least two"):
        p.left_arc("dep")
    with pytest.raises(ValueError, match="at least two"):
        p.right_arc("dep")


def test_invalid_transition_name_raises():
    with pytest.raises(ValueError, match="unknown transition"):
        Transition("JUMP")


# -- oracle ------------------------------------------------------------

def test_oracle_shifts_first_for_cat_sentence():
    p = Parser(CAT)
    assert oracle_action(p, set(CAT_GOLD)) == Transition(SHIFT)


def test_oracle_picks_left_arc_for_determiner():
    # After shifting "The cat": stack [0, 1, 2], gold has cat -> The (det).
    p = Parser(CAT)
    p.shift()
    p.shift()
    assert oracle_action(p, set(CAT_GOLD)) == Transition(LEFT_ARC, "det")


# -- full parses -------------------------------------------------------

def test_full_parse_cat_sentence():
    arcs, transitions = parse(CAT, CAT_GOLD)
    assert arcs == set(CAT_GOLD)
    assert len(transitions) == 2 * len(CAT)  # 12 for 6 tokens
    assert is_valid_tree(arcs, len(CAT))


def test_full_parse_eats_sentence():
    arcs, transitions = parse(EATS, EATS_GOLD)
    assert arcs == set(EATS_GOLD)
    assert (0, 2, "root") in arcs
    assert (2, 1, "nsubj") in arcs
    assert (2, 4, "obj") in arcs
    assert len(transitions) == 8
    assert is_valid_tree(arcs, len(EATS))


def test_parse_sentence_all_examples():
    for sentence, gold in EXAMPLES.items():
        tokens, arcs, transitions = parse_sentence(sentence)
        assert tokens == sentence.split()
        assert arcs == set(gold)
        assert len(transitions) == 2 * len(tokens)
        assert is_valid_tree(arcs, len(tokens))


# -- CoNLL output ------------------------------------------------------

def test_to_conll_exact_output():
    arcs, _ = parse(EATS, EATS_GOLD)
    expected = (
        "1\tShe\t2\tnsubj\n"
        "2\teats\t0\troot\n"
        "3\tan\t4\tdet\n"
        "4\tapple\t2\tobj"
    )
    assert to_conll(EATS, arcs) == expected


def test_to_conll_missing_head_raises():
    with pytest.raises(ValueError, match="has no head"):
        to_conll(EATS, {(0, 2, "root")})


# -- tree validity -----------------------------------------------------

def test_is_valid_tree_rejects_multi_root_and_cycles():
    assert not is_valid_tree({(0, 1, "root"), (0, 2, "root")}, 2)
    assert not is_valid_tree({(2, 1, "x"), (1, 2, "y")}, 2)  # cycle
    assert not is_valid_tree({(0, 1, "root")}, 2)  # token 2 headless
    assert is_valid_tree({(0, 2, "root"), (2, 1, "nsubj")}, 2)


# -- validation errors -------------------------------------------------

def test_empty_token_list_raises():
    with pytest.raises(ValueError, match="empty token list"):
        parse([], [])


def test_non_string_token_raises():
    with pytest.raises(TypeError, match="must be a string"):
        parse(["She", 42], EATS_GOLD)


def test_gold_arcs_wrong_count_raises():
    with pytest.raises(ValueError, match="one head per token"):
        parse(EATS, EATS_GOLD[:2])


def test_gold_arcs_duplicate_dependent_raises():
    bad = [(0, 2, "root"), (2, 1, "nsubj"), (2, 1, "obj"), (4, 3, "det")]
    with pytest.raises(ValueError, match="already has a head"):
        validate_gold_arcs(EATS, bad)


def test_gold_arcs_out_of_range_raises():
    bad = [(0, 2, "root"), (2, 1, "nsubj"), (2, 4, "obj"), (4, 9, "det")]
    with pytest.raises(ValueError, match="out of range"):
        validate_gold_arcs(EATS, bad)


def test_gold_arcs_cycle_raises():
    # A 1<->2 cycle plus a genuine root arc, so the cycle check fires.
    bad = [(0, 3, "root"), (2, 1, "x"), (1, 2, "y")]
    with pytest.raises(ValueError, match="cycle"):
        validate_gold_arcs(["a", "b", "c"], bad)


def test_gold_arcs_multiple_roots_raises():
    bad = [(0, 1, "root"), (0, 2, "root"), (2, 3, "det"), (2, 4, "obj")]
    with pytest.raises(ValueError, match="exactly one root"):
        validate_gold_arcs(EATS, bad)


def test_parse_sentence_unknown_sentence_raises():
    with pytest.raises(ValueError, match="unknown sentence"):
        parse_sentence("The moon is made of cheese")


# -- demo runs standalone from any directory ---------------------------

def test_demo_runs_from_another_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "/home/hatch/workspace/daily-builds/dependency_parser/demo.py"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "The cat sat on the mat" in result.stdout
    assert "Transitions used: 12" in result.stdout
    assert "Valid tree: True" in result.stdout
