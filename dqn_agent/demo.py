"""Demo: DQN learns a 5x5 gridworld with a wall in the middle.

The agent starts at (0, 0) and must reach the goal at (4, 4). Success
rate is measured with a greedy policy before and after training.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dqn_agent.model import GridWorld, DQNAgent


def main():
    walls = [(2, 1), (2, 2), (2, 3)]  # a wall with gaps at both ends
    env = GridWorld(size=5, walls=walls, start=(0, 0), goal=(4, 4))
    agent = DQNAgent(env.n_states, env.n_actions, hidden_dim=64, lr=0.01,
                     gamma=0.99, seed=42)
    before = agent.evaluate(env, episodes=50)
    print(f"Success rate before training: {before:.2f}")
    returns = agent.train(env, episodes=300, epsilon_start=1.0,
                          epsilon_end=0.05, epsilon_decay=0.99)
    after = agent.evaluate(env, episodes=50)
    print(f"Success rate after 300 episodes: {after:.2f}")
    print(f"Mean return, first 50 episodes: {np.mean(returns[:50]):.2f}")
    print(f"Mean return, last 50 episodes: {np.mean(returns[-50:]):.2f}")
    # Show the greedy path from the start.
    state = env.reset()
    path = [env.state]
    done = False
    while not done and len(path) < 50:
        action = agent.act(state, epsilon=0.0)
        state, _, done = env.step(action)
        path.append(env.state)
    print(f"Greedy path from start ({len(path) - 1} steps): {path}")


if __name__ == "__main__":
    main()
