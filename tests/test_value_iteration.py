"""Tests for value_iteration."""

import numpy as np
import pytest

from value_iteration.model import (
    GridworldMDP,
    follow_policy,
    greedy_policy,
    policy_evaluation,
    policy_iteration,
    shortest_path_length,
    value_iteration,
)


def make_mdp():
    return GridworldMDP(rows=4, cols=4, start=(0, 0), goal=(3, 3),
                        walls=[(1, 1), (2, 1)])


def test_transitions_wall_bump_and_goal():
    mdp = make_mdp()
    # From (1, 0), moving right hits the wall at (1, 1): stay, -1, not done.
    assert mdp.transitions(mdp.state_index((1, 0)), 1) == [
        (1.0, mdp.state_index((1, 0)), -1.0, False)]
    # From (3, 2), moving right reaches the goal: +10, done.
    assert mdp.transitions(mdp.state_index((3, 2)), 1) == [
        (1.0, mdp.goal_state, 10.0, True)]
    # The goal is absorbing with reward 0.
    assert mdp.transitions(mdp.goal_state, 0) == [(1.0, mdp.goal_state, 0.0, True)]
    assert mdp.is_terminal(mdp.goal_state) is True
    assert mdp.is_terminal(mdp.start_state) is False


def test_invalid_mdp_and_transitions_raise():
    with pytest.raises(ValueError):
        GridworldMDP(rows=0, cols=4)
    with pytest.raises(ValueError):
        GridworldMDP(rows=3, cols=3, start=(0, 0), goal=(0, 0))
    mdp = make_mdp()
    with pytest.raises(ValueError):
        mdp.transitions(99, 0)
    with pytest.raises(ValueError):
        mdp.transitions(0, 4)
    with pytest.raises(ValueError):
        mdp.cell(16)


def test_value_iteration_finds_optimal_values():
    mdp = make_mdp()
    values, policy, sweeps = value_iteration(mdp, gamma=0.99, theta=1e-6)
    assert sweeps > 1
    # Optimal 6-step route: V(start) = -sum(gamma^0..4) + 10*gamma^5.
    expected = -sum(0.99 ** k for k in range(5)) + 10 * 0.99 ** 5
    assert values[mdp.start_state] == pytest.approx(expected, abs=1e-4)
    assert values[mdp.goal_state] == pytest.approx(0.0)
    path, reached = follow_policy(mdp, policy)
    assert reached is True
    assert len(path) - 1 == shortest_path_length(mdp) == 6


def test_policy_iteration_agrees_with_value_iteration():
    mdp = make_mdp()
    vi_values, vi_policy, _ = value_iteration(mdp, gamma=0.99, theta=1e-6)
    pi_values, pi_policy, rounds = policy_iteration(mdp, gamma=0.99, theta=1e-6)
    assert rounds >= 1
    assert np.array_equal(vi_policy, pi_policy)
    assert np.max(np.abs(vi_values - pi_values)) < 1e-4


def test_policy_evaluation_matches_optimal_values():
    mdp = make_mdp()
    values, policy, _ = value_iteration(mdp, gamma=0.99, theta=1e-6)
    evaluated = policy_evaluation(mdp, policy, gamma=0.99, theta=1e-6)
    assert np.max(np.abs(evaluated - values)) < 1e-4
    with pytest.raises(ValueError):
        policy_evaluation(mdp, [0, 0, 0], gamma=0.99)


def test_greedy_policy_from_values_and_validation():
    mdp = make_mdp()
    values, _, _ = value_iteration(mdp, gamma=0.99, theta=1e-6)
    policy = greedy_policy(mdp, values, gamma=0.99)
    assert policy.shape == (mdp.n_states,)
    assert set(policy.tolist()) <= {0, 1, 2, 3}
    with pytest.raises(ValueError):
        value_iteration(mdp, gamma=1.0)
    with pytest.raises(ValueError):
        value_iteration(mdp, theta=0)
    with pytest.raises(TypeError):
        value_iteration("not an mdp")


def test_shortest_path_length_and_unreachable():
    mdp = make_mdp()
    assert shortest_path_length(mdp) == 6
    blocked = GridworldMDP(rows=3, cols=3, start=(0, 0), goal=(2, 2),
                           walls=[(1, 0), (1, 1), (1, 2)])
    assert shortest_path_length(blocked) is None
