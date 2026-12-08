"""Tests for beam_search_decoder.beam_search."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from beam_search_decoder.beam_search import (
    TOY_TABLE, Hypothesis, beam_search, greedy_decode, transition_step_fn,
)


def test_beam_finds_best_sequence():
    results = beam_search(transition_step_fn(TOY_TABLE), beam_width=3)
    assert results[0].tokens == ("b", "c", "</s>")
    assert results[0].finished
    assert math.exp(results[0].score) == pytest.approx(0.4 * 0.9 * 0.9)


def test_beam_beats_greedy():
    step_fn = transition_step_fn(TOY_TABLE)
    greedy = greedy_decode(step_fn)
    best = beam_search(step_fn, beam_width=3)[0]
    assert greedy.tokens == ("a", "d", "c", "</s>")
    assert best.score > greedy.score


def test_results_sorted_and_limited_to_beam_width():
    results = beam_search(transition_step_fn(TOY_TABLE), beam_width=2)
    assert len(results) <= 2
    assert results[0].score >= results[-1].score


def test_custom_step_fn_prefix():
    seen = []

    def step_fn(prefix):
        seen.append(prefix)
        return {"x": math.log(0.5), "</s>": math.log(0.5)} if len(prefix) < 3 \
            else {"</s>": 0.0}

    results = beam_search(step_fn, beam_width=2, max_length=5)
    assert seen[0] == ("<s>",)
    assert all(h.finished for h in results)


def test_max_length_returns_unfinished():
    step_fn = lambda prefix: {"loop": math.log(0.9), "</s>": math.log(0.1)}
    results = beam_search(step_fn, beam_width=1, max_length=3)
    # greedy keeps looping; finished hyps exist though (loop, </s>) etc.
    assert results[0].finished
    never = beam_search(lambda p: {"loop": 0.0}, beam_width=2, max_length=4)
    assert never[0].tokens == ("loop",) * 4
    assert not never[0].finished


def test_length_penalty_changes_ranking():
    # Short: prob 0.5 in 1 token. Long: 0.9^3=0.729 over 3 tokens.
    table = {"<s>": {"</s>": 0.5, "a": 0.5},
             "a": {"b": 0.9, "</s>": 0.1},
             "b": {"</s>": 0.9, "a": 0.1}}
    # Note first-step probs: </s> .5 vs a .5; a b </s> = .5*.9*.9=.405
    plain = beam_search(transition_step_fn(table), beam_width=3)
    assert plain[0].tokens == ("</s>",)
    penalised = beam_search(transition_step_fn(table), beam_width=3,
                            length_penalty=1.0)
    # normalised: </s> log(.5)/1=-0.693 ; a b </s> log(.405)/3=-0.301
    assert penalised[0].tokens == ("a", "b", "</s>")


def test_hypothesis_normalized_score():
    hyp = Hypothesis(tokens=("a", "b", "</s>"), score=-0.9, finished=True)
    assert hyp.normalized_score(0.0) == pytest.approx(-0.9)
    assert hyp.normalized_score(1.0) == pytest.approx(-0.3)
    with pytest.raises(ValueError):
        hyp.normalized_score(-1.0)


def test_transition_step_fn_converts_to_log():
    step_fn = transition_step_fn({"<s>": {"a": 0.25, "b": 0.75}})
    out = step_fn(("<s>",))
    assert out["a"] == pytest.approx(math.log(0.25))
    with pytest.raises(KeyError):
        step_fn(("<s>", "missing"))


def test_transition_table_validation():
    with pytest.raises(ValueError):
        transition_step_fn({})
    with pytest.raises(ValueError):
        transition_step_fn({"<s>": {"a": 0.8, "b": 0.8}})  # sums > 1
    with pytest.raises(ValueError):
        transition_step_fn({"<s>": {"a": 0.0}})
    with pytest.raises(ValueError):
        transition_step_fn({"<s>": {"a": 1.5}})
    with pytest.raises(ValueError):
        transition_step_fn({"<s>": {}})


def test_beam_search_validation():
    step_fn = transition_step_fn(TOY_TABLE)
    with pytest.raises(TypeError):
        beam_search("not callable")
    with pytest.raises(ValueError):
        beam_search(step_fn, beam_width=0)
    with pytest.raises(ValueError):
        beam_search(step_fn, max_length=0)
    with pytest.raises(ValueError):
        beam_search(step_fn, length_penalty=-0.5)
    with pytest.raises(ValueError):
        beam_search(step_fn, start_token="</s>", end_token="</s>")


def test_step_fn_output_validation():
    with pytest.raises(ValueError):
        beam_search(lambda p: {})
    with pytest.raises(ValueError):
        beam_search(lambda p: {"a": 0.5})  # positive log-prob
    with pytest.raises(TypeError):
        beam_search(lambda p: ["a"])
    with pytest.raises(ValueError):
        beam_search(lambda p: {"a": float("-inf")})


def test_deterministic_ties():
    step_fn = lambda p: {"b": math.log(0.5), "a": math.log(0.5)} \
        if p[-1] == "<s>" else {"</s>": 0.0}
    results = beam_search(step_fn, beam_width=2)
    assert [h.tokens for h in results] == [("a", "</s>"), ("b", "</s>")]
