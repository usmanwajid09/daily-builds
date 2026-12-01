"""Contextual bandit with LinUCB and an epsilon-greedy baseline."""

from contextual_bandit.model import (
    EpsilonGreedyBandit,
    LinUCB,
    SyntheticContextualEnv,
    run_bandit,
)

__all__ = [
    "EpsilonGreedyBandit",
    "LinUCB",
    "SyntheticContextualEnv",
    "run_bandit",
]
