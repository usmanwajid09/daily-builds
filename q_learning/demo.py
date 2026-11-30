"""Tabular Q-learning for a 4x4 gridworld.

The agent learns, from scratch, the shortest route from the top-left
corner to the goal in the bottom-right corner, around a wall.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from q_learning.model import ACTIONS, GridWorld, QLearningAgent, shortest_path_length


def main():
    walls = [(1, 1), (2, 1)]
    env = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3), walls=walls)
    agent = QLearningAgent(env, alpha=0.2, gamma=0.99, epsilon=0.3, seed=0)

    print(f"Grid: {env.rows}x{env.cols}, start {env.start}, goal {env.goal}, walls {sorted(walls)}")
    print(f"Shortest possible path: {shortest_path_length(env)} steps")
    print(f"Success rate before training: {agent.evaluate(episodes=100):.2f}")

    rewards = agent.train(episodes=2000, max_steps=50,
                          epsilon_decay=0.995, min_epsilon=0.01)
    print(f"Mean reward, first 100 episodes: {np.mean(rewards[:100]):.2f}")
    print(f"Mean reward, last 100 episodes:  {np.mean(rewards[-100:]):.2f}")
    print(f"Success rate after training: {agent.evaluate(episodes=100):.2f}")

    path, reached = agent.greedy_path()
    print(f"Greedy path reaches goal: {reached}")
    print(f"Greedy path ({len(path) - 1} steps): {path}")

    policy = agent.greedy_policy()
    print("Greedy policy (u=up, r=right, d=down, l=left, G=goal, #=wall):")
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


if __name__ == "__main__":
    main()
