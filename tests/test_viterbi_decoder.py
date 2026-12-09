"""Tests for viterbi_decoder.viterbi."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from viterbi_decoder.viterbi import HMM, viterbi_decode

STATES = ["Rainy", "Sunny"]
START = {"Rainy": 0.6, "Sunny": 0.4}
TRANS = {"Rainy": {"Rainy": 0.7, "Sunny": 0.3},
         "Sunny": {"Rainy": 0.4, "Sunny": 0.6}}
EMIT = {"Rainy": {"walk": 0.1, "shop": 0.4, "clean": 0.5},
        "Sunny": {"walk": 0.6, "shop": 0.3, "clean": 0.1}}


def make():
    return HMM(STATES, START, TRANS, EMIT)


def test_wikipedia_example():
    path, log_prob, prob = make().decode(["walk", "shop", "clean"])
    assert path == ["Sunny", "Rainy", "Rainy"]
    assert prob == pytest.approx(0.01344)
    assert log_prob == pytest.approx(math.log(0.01344))


def test_single_observation():
    path, _, prob = make().decode(["walk"])
    assert path == ["Sunny"]  # 0.4*0.6 > 0.6*0.1
    assert prob == pytest.approx(0.24)


def test_path_length_matches_observations():
    obs = ["walk"] * 20
    path, log_prob, prob = make().decode(obs)
    assert len(path) == 20
    assert set(path) <= set(STATES)
    assert prob == pytest.approx(math.exp(log_prob))


def test_long_sequence_no_underflow_in_log_space():
    path, log_prob, _ = make().decode(["clean"] * 500)
    assert len(path) == 500
    assert math.isfinite(log_prob) and log_prob < 0


def test_best_path_beats_alternatives():
    hmm = make()
    obs = ["walk", "shop", "clean"]
    _, best_log, _ = hmm.decode(obs)
    for alt in (["Rainy"] * 3, ["Sunny"] * 3, ["Sunny", "Sunny", "Rainy"]):
        assert best_log >= hmm.path_log_probability(alt, obs)


def test_path_log_probability_value():
    hmm = make()
    lp = hmm.path_log_probability(["Sunny", "Rainy", "Rainy"],
                                  ["walk", "shop", "clean"])
    assert lp == pytest.approx(math.log(0.01344))


def test_convenience_wrapper():
    path, _, _ = viterbi_decode(STATES, START, TRANS, EMIT, ["clean"])
    assert path == ["Rainy"]


def test_empty_observations_rejected():
    with pytest.raises(ValueError):
        make().decode([])


def test_impossible_observation_rejected():
    with pytest.raises(ValueError):
        make().decode(["swim"])


def test_distribution_must_sum_to_one():
    with pytest.raises(ValueError):
        HMM(STATES, {"Rainy": 0.6, "Sunny": 0.3}, TRANS, EMIT)


def test_missing_state_keys_rejected():
    with pytest.raises(ValueError):
        HMM(STATES, {"Rainy": 1.0}, TRANS, EMIT)
    with pytest.raises(ValueError):
        HMM(STATES, START, {"Rainy": TRANS["Rainy"]}, EMIT)


def test_probability_out_of_range_rejected():
    bad = {"Rainy": {"walk": 1.1, "shop": -0.1, "clean": 0.0},
           "Sunny": EMIT["Sunny"]}
    with pytest.raises(ValueError):
        HMM(STATES, START, TRANS, bad)


def test_duplicate_and_empty_states_rejected():
    with pytest.raises(ValueError):
        HMM([], {}, {}, {})
    with pytest.raises(ValueError):
        HMM(["A", "A"], START, TRANS, EMIT)


def test_path_validation():
    hmm = make()
    with pytest.raises(ValueError):
        hmm.path_log_probability(["Sunny"], ["walk", "shop"])
    with pytest.raises(ValueError):
        hmm.path_log_probability(["Cloudy"], ["walk"])
