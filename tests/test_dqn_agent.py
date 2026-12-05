"""Tests for dqn_agent."""
import numpy as np
import pytest

from dqn_agent.model import GridWorld, MLP, ReplayBuffer, DQNAgent


def make_env():
    return GridWorld(size=5, walls=[(2, 1), (2, 2), (2, 3)],
                     start=(0, 0), goal=(4, 4))


def test_gridworld_reset_and_goal():
    env = make_env()
    s = env.reset()
    assert s.shape == (25,)
    assert s[0] == 1.0 and s.sum() == 1.0
    env.state = (4, 3)
    _, reward, done = env.step(3)  # right into the goal
    assert done and reward == 10.0


def test_gridworld_wall_blocks_movement():
    env = make_env()
    env.state = (2, 0)
    _, reward, done = env.step(3)  # right into a wall at (2, 1)
    assert env.state == (2, 0)
    assert reward == -1.0
    assert not done


def test_gridworld_invalid_action_and_params():
    env = make_env()
    with pytest.raises(ValueError):
        env.step(4)
    with pytest.raises(ValueError):
        GridWorld(size=1)
    with pytest.raises(ValueError):
        GridWorld(size=5, walls=[(9, 9)])
    with pytest.raises(ValueError):
        GridWorld(size=5, start=(0, 0), goal=(0, 0))


def test_mlp_forward_shapes():
    net = MLP(input_dim=25, hidden_dim=16, output_dim=4, seed=0)
    out, _ = net.forward(np.zeros(25))
    assert out.shape == (4,)
    batch, _ = net.forward(np.zeros((8, 25)))
    assert batch.shape == (8, 4)


def test_mlp_train_step_reduces_loss():
    rng = np.random.default_rng(0)
    net = MLP(input_dim=4, hidden_dim=8, output_dim=2, seed=0)
    X = rng.normal(size=(16, 4))
    T = rng.normal(size=(16, 2))
    q0, _ = net.forward(X)
    loss0 = float(np.mean((q0 - T) ** 2))
    for _ in range(50):
        net.train_step(X, T, lr=0.05)
    q1, _ = net.forward(X)
    loss1 = float(np.mean((q1 - T) ** 2))
    assert loss1 < loss0 * 0.5


def test_replay_buffer_capacity_and_sample():
    buf = ReplayBuffer(capacity=3)
    for i in range(5):
        buf.add((np.zeros(2), 0, 0.0, np.zeros(2), False))
    assert len(buf) == 3
    states, actions, rewards, next_states, dones = buf.sample(
        2, np.random.default_rng(0))
    assert states.shape == (2, 2)
    assert actions.shape == (2,)
    with pytest.raises(ValueError):
        buf.sample(10, np.random.default_rng(0))
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)


def test_agent_act_valid_and_greedy():
    env = make_env()
    agent = DQNAgent(env.n_states, env.n_actions, seed=1)
    a = agent.act(env.reset(), epsilon=0.0)
    assert 0 <= a < 4
    with pytest.raises(ValueError):
        agent.act(np.zeros(3), epsilon=0.0)
    with pytest.raises(ValueError):
        agent.act(env.reset(), epsilon=1.5)


def test_agent_learns_gridworld():
    env = make_env()
    agent = DQNAgent(env.n_states, env.n_actions, hidden_dim=64, lr=0.01,
                     gamma=0.99, seed=42)
    before = agent.evaluate(env, episodes=20)
    agent.train(env, episodes=300, epsilon_start=1.0, epsilon_end=0.05,
                epsilon_decay=0.99)
    after = agent.evaluate(env, episodes=50)
    assert after >= 0.9
    assert after > before


def test_target_network_syncs():
    env = make_env()
    agent = DQNAgent(env.n_states, env.n_actions, target_update=2, seed=0)
    for _ in range(40):
        agent.remember(np.eye(25)[0], 0, -0.1, np.eye(25)[1], False)
    for _ in range(4):
        agent.learn()
    assert np.allclose(agent.target_net.W1, agent.q_net.W1)


def test_invalid_agent_params():
    with pytest.raises(ValueError):
        DQNAgent(25, 4, gamma=1.5)
    with pytest.raises(ValueError):
        DQNAgent(25, 4, epsilon=-0.1)
    with pytest.raises(ValueError):
        DQNAgent(25, 4, lr=0.0)
