"""Demo: REINFORCE learns to navigate a 4x4 gridworld to the goal.

The grid has a pit at (1, 1) (-1 reward) and the goal at (3, 3) (+1).
Each step costs 0.01. A random policy almost never succeeds; after
training the greedy policy should reach the goal nearly every time.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from policy_gradient.model import GridWorld, PolicyGradientAgent


def main():
    env = GridWorld(size=4, start=(0, 0), goal=(3, 3), pits=((1, 1),))
    agent = PolicyGradientAgent(n_states=env.n_states, lr=0.1,
                                baseline_lr=0.1, gamma=0.99, seed=0)

    before = agent.evaluate(env, episodes=50)
    print(f"Success rate before training (greedy): {before:.2f}")

    returns = agent.train(env, episodes=800)
    print(f"Mean return, first 100 episodes: {np.mean(returns[:100]):+.3f}")
    print(f"Mean return, last 100 episodes:  {np.mean(returns[-100:]):+.3f}")

    after = agent.evaluate(env, episodes=50)
    print(f"Success rate after training (greedy):  {after:.2f}")

    print("Learned greedy policy (arrows show the best action per cell):")
    arrows = ["^", "v", "<", ">"]
    for r in range(env.size):
        row = []
        for c in range(env.size):
            cell = (r, c)
            if cell == env.goal:
                row.append("G")
            elif cell in env.pits:
                row.append("X")
            else:
                row.append(arrows[agent.greedy_action(env.state_index(cell))])
        print("  " + " ".join(row))


if __name__ == "__main__":
    main()
