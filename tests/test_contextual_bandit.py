"""Tests for contextual_bandit."""

import numpy as np
import pytest

from contextual_bandit.model import (
    EpsilonGreedyBandit,
    LinUCB,
    SyntheticContextualEnv,
    run_bandit,
)


def test_linucb_select_returns_valid_arm_and_scores_shape():
    agent = LinUCB(n_arms=3, dim=4, alpha=1.0)
    contexts = np.zeros((3, 4))
    assert agent.select(contexts) in (0, 1, 2)
    scores = agent.ucb_scores(contexts)
    assert scores.shape == (3,)
    # With no data, all thetas are 0 and all bonuses are equal.
    assert np.allclose(scores, scores[0])


def test_linucb_update_learns_arm_weights():
    agent = LinUCB(n_arms=2, dim=2, alpha=0.0)
    # Arm 0 always pays +1 for context (1, 0); arm 1 always pays -1.
    for _ in range(20):
        agent.update(0, np.array([1.0, 0.0]), 1.0)
        agent.update(1, np.array([1.0, 0.0]), -1.0)
    theta0 = agent.theta(0)
    theta1 = agent.theta(1)
    assert theta0[0] > 0.5
    assert theta1[0] < -0.5
    contexts = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert agent.select(contexts) == 0


def test_linucb_exploration_bonus_favours_untried_directions():
    agent = LinUCB(n_arms=2, dim=2, alpha=1.0)
    # Observe arm 0 only along (1, 0); its bonus in that direction shrinks
    # while the unseen (0, 1) direction keeps the full prior bonus.
    for _ in range(10):
        agent.update(0, np.array([1.0, 0.0]), 0.0)
    tried = np.array([[1.0, 0.0], [1.0, 0.0]])
    untried = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert agent.ucb_scores(untried)[0] > agent.ucb_scores(tried)[0]


def test_validation_errors():
    with pytest.raises(ValueError):
        LinUCB(n_arms=0, dim=2)
    with pytest.raises(ValueError):
        LinUCB(n_arms=2, dim=0)
    with pytest.raises(ValueError):
        LinUCB(n_arms=2, dim=2, alpha=-1)
    agent = LinUCB(n_arms=2, dim=2)
    with pytest.raises(ValueError):
        agent.select(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        agent.update(2, np.array([1.0, 0.0]), 1.0)
    with pytest.raises(ValueError):
        agent.update(0, np.array([1.0]), 1.0)
    with pytest.raises(ValueError):
        agent.update(0, np.array([1.0, 0.0]), np.inf)
    with pytest.raises(ValueError):
        EpsilonGreedyBandit(n_arms=2, epsilon=1.5)
    with pytest.raises(ValueError):
        run_bandit(agent, SyntheticContextualEnv(seed=0), rounds=0)


def test_env_rewards_match_true_thetas():
    env = SyntheticContextualEnv(n_arms=3, dim=4, noise_std=0.0, seed=0)
    contexts = env.sample_contexts()
    assert contexts.shape == (3, 4)
    expected = env.expected_rewards(contexts)
    for arm in range(3):
        assert env.reward(arm, contexts[arm]) == pytest.approx(expected[arm])
    with pytest.raises(ValueError):
        env.reward(3, contexts[0])


def test_linucb_beats_context_blind_baseline():
    env = SyntheticContextualEnv(n_arms=3, dim=4, noise_std=0.1, seed=0)
    linucb = LinUCB(n_arms=3, dim=4, alpha=1.0)
    reward, regret = run_bandit(linucb, env, rounds=500)
    env2 = SyntheticContextualEnv(n_arms=3, dim=4, noise_std=0.1, seed=0)
    greedy = EpsilonGreedyBandit(n_arms=3, epsilon=0.1, seed=0)
    reward2, regret2 = run_bandit(greedy, env2, rounds=500)
    assert np.isfinite(reward) and np.isfinite(regret)
    assert regret < regret2
    assert reward > reward2
    assert sum(linucb.counts) == 500
