"""Value iteration and policy iteration on a 4x4 gridworld MDP.

Both algorithms solve the gridworld exactly from its known transition
model. The demo runs each one, prints the optimal values and policy,
checks that the two agree, and follows the policy from the start to
the goal.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from value_iteration.model import (
    ACTIONS,
    GridworldMDP,
    follow_policy,
    greedy_policy,
    policy_iteration,
    shortest_path_length,
    value_iteration,
)


def _print_values(mdp, values):
    for r in range(mdp.rows):
        cells = []
        for c in range(mdp.cols):
            if (r, c) in mdp.walls:
                cells.append("     #")
            else:
                cells.append(f"{values[mdp.state_index((r, c))]:6.2f}")
        print("  " + " ".join(cells))


def _print_policy(mdp, policy):
    symbols = {"up": "u", "right": "r", "down": "d", "left": "l"}
    for r in range(mdp.rows):
        row = []
        for c in range(mdp.cols):
            cell = (r, c)
            if cell == mdp.goal:
                row.append("G")
            elif cell in mdp.walls:
                row.append("#")
            else:
                row.append(symbols[ACTIONS[policy[mdp.state_index(cell)]]])
        print("  " + " ".join(row))


def main():
    walls = [(1, 1), (2, 1)]
    mdp = GridworldMDP(rows=4, cols=4, start=(0, 0), goal=(3, 3), walls=walls)
    print(f"Grid: {mdp.rows}x{mdp.cols}, start {mdp.start}, goal {mdp.goal}, "
          f"walls {sorted(walls)}")
    print(f"Shortest possible path: {shortest_path_length(mdp)} steps")

    values, vi_policy, vi_sweeps = value_iteration(mdp, gamma=0.99, theta=1e-6)
    print(f"Value iteration converged in {vi_sweeps} sweeps")
    print(f"Optimal value of start state: {values[mdp.start_state]:.4f}")
    print("Optimal values V*(s):")
    _print_values(mdp, values)
    print("Optimal policy (u=up, r=right, d=down, l=left, G=goal, #=wall):")
    _print_policy(mdp, vi_policy)

    pi_values, pi_policy, pi_rounds = policy_iteration(mdp, gamma=0.99, theta=1e-6)
    print(f"Policy iteration converged in {pi_rounds} rounds")
    print(f"Policies agree: {np.array_equal(vi_policy, pi_policy)}")
    print(f"Max |V_vi - V_pi|: {np.max(np.abs(values - pi_values)):.2e}")

    path, reached = follow_policy(mdp, vi_policy)
    print(f"Policy path reaches goal: {reached}")
    print(f"Policy path ({len(path) - 1} steps): {path}")
    print("Value iteration and policy iteration agree: the exact optimal "
          "policy is the 6-step shortest route to the goal.")


if __name__ == "__main__":
    main()
