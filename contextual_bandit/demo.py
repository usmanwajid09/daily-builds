"""Contextual bandit: LinUCB vs context-blind epsilon-greedy.

Each round a fresh context vector arrives for each of 3 arms and the
reward is a linear function of the chosen arm's context. LinUCB learns
a ridge model per arm and explores where it is uncertain; the baseline
ignores the context and just plays the arm with the best average reward
so far. Both run for 1000 rounds in the same environment.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from contextual_bandit.model import (
    EpsilonGreedyBandit,
    LinUCB,
    SyntheticContextualEnv,
    run_bandit,
)


def main():
    n_arms, dim, rounds = 3, 4, 1000
    print(f"Arms: {n_arms}, context dim: {dim}, rounds: {rounds}")

    env = SyntheticContextualEnv(n_arms=n_arms, dim=dim, noise_std=0.1, seed=0)
    linucb = LinUCB(n_arms=n_arms, dim=dim, alpha=1.0)
    reward, regret = run_bandit(linucb, env, rounds)
    print(f"LinUCB:            total reward {reward:8.2f}, "
          f"total regret {regret:7.2f} (avg {regret / rounds:.4f}/round)")
    print(f"  LinUCB arm pulls: {list(linucb.counts)}")

    env2 = SyntheticContextualEnv(n_arms=n_arms, dim=dim, noise_std=0.1, seed=0)
    greedy = EpsilonGreedyBandit(n_arms=n_arms, epsilon=0.1, seed=0)
    reward2, regret2 = run_bandit(greedy, env2, rounds)
    print(f"Epsilon-greedy:    total reward {reward2:8.2f}, "
          f"total regret {regret2:7.2f} (avg {regret2 / rounds:.4f}/round)")
    print(f"  Epsilon-greedy arm pulls: {list(greedy.counts)}")

    print(f"LinUCB earns {reward - reward2:.2f} more reward and cuts regret "
          f"by {100.0 * (1 - regret / regret2):.1f}% — using the context "
          f"beats ignoring it.")


if __name__ == "__main__":
    main()
