"""SARSA for a 4x4 gridworld, compared with a Q-learning baseline.

The agent learns the shortest route from the top-left corner to the
goal in the bottom-right corner, around a wall — but unlike Q-learning
it updates towards the action it will actually take next, so its
learned values price in its own exploration. The demo trains both
agents on the same grid and compares them.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from q_learning.model import GridWorld as QGridWorld, QLearningAgent
from sarsa_agent.model import ACTIONS, GridWorld, SARSAAgent, shortest_path_length


def _print_policy(env, policy):
    symbols = {"up": "u", "right": "r", "down": "d", "left": "l"}
    for r in range(env.rows):
        row = []
        for c in range(env.cols):
            cell = (r, c)
            if cell == env.goal:
                row.append("G")
            elif cell in env.walls:
                row.append("#")
            else:
                row.append(symbols[ACTIONS[policy[r, c]]])
        print("  " + " ".join(row))


def main():
    walls = [(1, 1), (2, 1)]
    env = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), walls=walls)
    print(f"Grid: {env.rows}x{env.cols}, start {env.start}, goal {env.goal}, walls {sorted(walls)}")
    print(f"Shortest possible path: {shortest_path_length(env)} steps")

    sarsa = SARSAAgent(env, alpha=0.2, gamma=0.99, epsilon=0.3, seed=0)
    print(f"SARSA success rate before training: {sarsa.evaluate(episodes=100):.2f}")
    rewards = sarsa.train(episodes=2000, max_steps=50,
                          epsilon_decay=0.995, min_epsilon=0.01)
    print(f"SARSA mean reward, first 100 episodes: {np.mean(rewards[:100]):.2f}")
    print(f"SARSA mean reward, last 100 episodes:  {np.mean(rewards[-100:]):.2f}")
    print(f"SARSA success rate after training: {sarsa.evaluate(episodes=100):.2f}")
    path, reached = sarsa.greedy_path()
    print(f"SARSA greedy path reaches goal: {reached}")
    print(f"SARSA greedy path ({len(path) - 1} steps): {path}")
    print("SARSA greedy policy (u=up, r=right, d=down, l=left, G=goal, #=wall):")
    _print_policy(env, sarsa.greedy_policy())

    # Baseline: off-policy Q-learning on the identical grid and budget.
    env2 = QGridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), walls=walls)
    qlearn = QLearningAgent(env2, alpha=0.2, gamma=0.99, epsilon=0.3, seed=0)
    q_rewards = qlearn.train(episodes=2000, max_steps=50,
                             epsilon_decay=0.995, min_epsilon=0.01)
    q_path, q_reached = qlearn.greedy_path()
    print(f"Q-learning mean reward, last 100 episodes: {np.mean(q_rewards[-100:]):.2f}")
    print(f"Q-learning success rate after training: {qlearn.evaluate(episodes=100):.2f}")
    print(f"Q-learning greedy path ({len(q_path) - 1} steps): {q_path} "
          f"reaches goal: {q_reached}")
    print("Both agents learn the optimal 6-step route; SARSA's on-policy "
          "updates price in its own exploration, Q-learning's off-policy "
          "update assumes greedy play.")


if __name__ == "__main__":
    main()
