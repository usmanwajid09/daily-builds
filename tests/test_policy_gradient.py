"""Tests for policy_gradient."""

import numpy as np
import pytest

from policy_gradient.model import (
    GridWorld,
    PolicyGradientAgent,
    discounted_returns,
)


def test_reset_and_goal():
    env = GridWorld(size=4, start=(0, 0), goal=(3, 3), pits=((1, 1),))
    assert env.reset() == 0
    # walk right, right, right, down, down, down -> goal
    total, done = 0.0, False
    for action in (3, 3, 3, 1, 1, 1):
        _, reward, done = env.step(action)
        total += reward
    assert done
    assert total == pytest.approx(1.0 - 5 * 0.01)


def test_pit_ends_episode():
    env = GridWorld(size=4, pits=((1, 1),))
    env.reset()
    env.step(1)  # down to (1, 0)
    _, reward, done = env.step(3)  # right into the pit
    assert done and reward == -1.0


def test_wall_bump_stays_put():
    env = GridWorld(size=4)
    env.reset()
    state, _, done = env.step(0)  # up from (0, 0) -> stays
    assert state == 0 and not done


def test_step_validation():
    env = GridWorld(size=3, goal=(2, 2), max_steps=2)
    with pytest.raises(ValueError):
        env.step(4)
    with pytest.raises(ValueError):
        env.step(-1)
    env.reset()
    env.step(3)
    env.step(3)
    with pytest.raises(ValueError):
        env.step(3)  # episode over (max_steps reached)


def test_invalid_grid():
    with pytest.raises(ValueError):
        GridWorld(size=1)
    with pytest.raises(ValueError):
        GridWorld(start=(0, 0), goal=(0, 0))
    with pytest.raises(ValueError):
        GridWorld(pits=((9, 9),))
    with pytest.raises(ValueError):
        GridWorld(pits=((0, 0),))  # pit on start


def test_discounted_returns():
    r = discounted_returns([1.0, 1.0, 1.0], gamma=1.0)
    assert np.allclose(r, [3.0, 2.0, 1.0])
    r = discounted_returns([1.0, 0.0, 0.0], gamma=0.5)
    assert np.allclose(r, [1.0, 0.0, 0.0])
    r = discounted_returns([0.0, 0.0, 2.0], gamma=0.5)
    assert np.allclose(r, [0.5, 1.0, 2.0])
    with pytest.raises(ValueError):
        discounted_returns([1.0], gamma=1.5)
    with pytest.raises(ValueError):
        discounted_returns([[1.0, 2.0]], gamma=0.9)


def test_action_probs_are_a_distribution():
    agent = PolicyGradientAgent(n_states=16, seed=0)
    for s in range(16):
        p = agent.action_probs(s)
        assert p.shape == (4,)
        assert np.allclose(p.sum(), 1.0)
        assert np.all(p > 0)
    with pytest.raises(ValueError):
        agent.action_probs(16)


def test_update_changes_policy_and_baseline():
    agent = PolicyGradientAgent(n_states=4, lr=0.5, baseline_lr=0.5,
                                gamma=1.0, seed=0)
    w_before = agent.W.copy()
    v_before = agent.v.copy()
    agent.update(states=[0, 1, 2], actions=[0, 1, 2], rewards=[0.0, 0.0, 1.0])
    assert not np.allclose(agent.W, w_before)
    assert not np.allclose(agent.v, v_before)
    # baseline for the rewarded state moved towards the return
    assert agent.v[2] > v_before[2]
    with pytest.raises(ValueError):
        agent.update(states=[0], actions=[0], rewards=[])
    with pytest.raises(ValueError):
        agent.update(states=[], actions=[], rewards=[])
    with pytest.raises(ValueError):
        agent.update(states=[0], actions=[9], rewards=[1.0])


def test_training_improves_success_rate():
    env = GridWorld(size=4, start=(0, 0), goal=(3, 3), pits=((1, 1),))
    agent = PolicyGradientAgent(n_states=env.n_states, lr=0.1,
                                baseline_lr=0.1, gamma=0.99, seed=0)
    before = agent.evaluate(env, episodes=50)
    agent.train(env, episodes=800)
    after = agent.evaluate(env, episodes=50)
    assert after > before
    assert after >= 0.9
