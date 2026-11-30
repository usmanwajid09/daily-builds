"""Tests for q_learning."""

import numpy as np
import pytest

from q_learning.model import GridWorld, QLearningAgent, shortest_path_length


def make_env():
    return GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), walls=[(1, 1), (2, 1)])


def test_step_moves_and_gives_step_penalty():
    env = make_env()
    env.reset()
    state, reward, done = env.step(1)  # right
    assert state == (0, 1)
    assert reward == -1.0
    assert done is False


def test_step_into_wall_stays_put():
    env = make_env()
    env.reset()
    env.step(2)  # down to (1, 0)
    state, reward, done = env.step(1)  # right into wall (1, 1)
    assert state == (1, 0)
    assert reward == -1.0
    assert done is False


def test_reaching_goal_gives_plus_ten_and_done():
    env = GridWorld(rows=2, cols=2, start=(0, 0), goal=(0, 1))
    env.reset()
    state, reward, done = env.step(1)
    assert state == (0, 1)
    assert reward == 10.0
    assert done is True


def test_invalid_action_and_grid_raise():
    env = make_env()
    env.reset()
    with pytest.raises(ValueError):
        env.step(4)
    with pytest.raises(ValueError):
        env.step(-1)
    with pytest.raises(ValueError):
        GridWorld(rows=0, cols=4)
    with pytest.raises(ValueError):
        GridWorld(rows=3, cols=3, start=(0, 0), goal=(0, 0))
    with pytest.raises(ValueError):
        GridWorld(rows=3, cols=3, start=(0, 0), goal=(2, 2), walls=[(2, 2)])
    with pytest.raises(ValueError):
        GridWorld(rows=3, cols=3, start=(5, 0), goal=(2, 2))


def test_q_update_moves_toward_target():
    env = make_env()
    agent = QLearningAgent(env, alpha=0.5, gamma=0.9, seed=0)
    before = agent.q_table[env.state_index((0, 0)), 1]
    agent.update((0, 0), 1, -1.0, (0, 1), done=False)
    after = agent.q_table[env.state_index((0, 0)), 1]
    assert after == pytest.approx(before + 0.5 * (-1.0 - before))
    with pytest.raises(ValueError):
        agent.update((0, 0), 9, -1.0, (0, 1), done=False)


def test_training_learns_optimal_path():
    env = make_env()
    agent = QLearningAgent(env, alpha=0.2, gamma=0.99, epsilon=0.3, seed=0)
    assert agent.evaluate(episodes=50) == 0.0
    agent.train(episodes=2000, epsilon_decay=0.995, min_epsilon=0.01)
    assert agent.evaluate(episodes=100) == 1.0
    path, reached = agent.greedy_path()
    assert reached is True
    assert len(path) - 1 == shortest_path_length(env) == 6


def test_shortest_path_length_and_unreachable():
    env = make_env()
    assert shortest_path_length(env) == 6
    blocked = GridWorld(rows=3, cols=3, start=(0, 0), goal=(2, 2),
                        walls=[(1, 0), (1, 1), (1, 2)])
    assert shortest_path_length(blocked) is None


def test_greedy_policy_shape_and_train_validation():
    env = make_env()
    agent = QLearningAgent(env, seed=1)
    assert agent.greedy_policy().shape == (4, 4)
    with pytest.raises(ValueError):
        agent.train(episodes=0)
    with pytest.raises(ValueError):
        QLearningAgent(env, alpha=0)
    with pytest.raises(ValueError):
        QLearningAgent(env, epsilon=1.5)
    with pytest.raises(TypeError):
        QLearningAgent("not an env")
