"""Contextual bandit with LinUCB (and an epsilon-greedy baseline).

Each round the agent sees a feature vector ("context") for every arm
and must pick one; the reward is (approximately) a linear function of
the chosen arm's context plus noise. LinUCB keeps, per arm, a ridge
regression of past contexts onto rewards and picks the arm with the
highest upper confidence bound::

    UCB_k(x) = theta_k . x + alpha * sqrt(x^T A_k^-1 x)

where ``theta_k = A_k^-1 b_k``. The second term is the exploration bonus:
arms whose contexts are unlike anything seen before get a large bonus,
so the agent explores exactly where it is uncertain. The baseline is
epsilon-greedy on per-arm average reward, which ignores the context
entirely — on a problem where the best arm depends on the context, it
should lose clearly.
"""

import numpy as np


class LinUCB:
    """Linear upper-confidence-bound contextual bandit."""

    def __init__(self, n_arms, dim, alpha=1.0):
        if not isinstance(n_arms, int) or n_arms <= 0:
            raise ValueError("n_arms must be a positive integer")
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.n_arms = n_arms
        self.dim = dim
        self.alpha = float(alpha)
        # A_k starts at the identity (ridge prior), b_k at zero.
        self._a = [np.eye(dim) for _ in range(n_arms)]
        self._b = [np.zeros(dim) for _ in range(n_arms)]
        self.counts = np.zeros(n_arms, dtype=int)

    def _check_contexts(self, contexts):
        contexts = np.asarray(contexts, dtype=float)
        if contexts.shape != (self.n_arms, self.dim):
            raise ValueError(
                f"contexts must have shape ({self.n_arms}, {self.dim}), "
                f"got {contexts.shape}")
        if not np.all(np.isfinite(contexts)):
            raise ValueError("contexts must be finite")
        return contexts

    def ucb_scores(self, contexts):
        """UCB score of every arm for the given contexts."""
        contexts = self._check_contexts(contexts)
        scores = np.zeros(self.n_arms)
        for k in range(self.n_arms):
            a_inv = np.linalg.inv(self._a[k])
            theta = a_inv @ self._b[k]
            x = contexts[k]
            bonus = self.alpha * float(np.sqrt(max(x @ a_inv @ x, 0.0)))
            scores[k] = float(theta @ x) + bonus
        return scores

    def select(self, contexts):
        """Arm index with the highest UCB score."""
        return int(np.argmax(self.ucb_scores(contexts)))

    def update(self, arm, context, reward):
        """Update arm ``arm`` with the observed ``(context, reward)``."""
        if not isinstance(arm, (int, np.integer)) or not 0 <= arm < self.n_arms:
            raise ValueError(f"arm must be an int in 0..{self.n_arms - 1}")
        context = np.asarray(context, dtype=float).reshape(-1)
        if context.shape != (self.dim,):
            raise ValueError(f"context must have length {self.dim}")
        if not np.all(np.isfinite(context)):
            raise ValueError("context must be finite")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        x = context
        self._a[arm] += np.outer(x, x)
        self._b[arm] += float(reward) * x
        self.counts[arm] += 1

    def theta(self, arm):
        """Current ridge estimate of arm ``arm``'s weight vector."""
        if not isinstance(arm, (int, np.integer)) or not 0 <= arm < self.n_arms:
            raise ValueError(f"arm must be an int in 0..{self.n_arms - 1}")
        return np.linalg.inv(self._a[arm]) @ self._b[arm]


class EpsilonGreedyBandit:
    """Context-blind baseline: epsilon-greedy on per-arm average reward."""

    def __init__(self, n_arms, epsilon=0.1, seed=None):
        if not isinstance(n_arms, int) or n_arms <= 0:
            raise ValueError("n_arms must be a positive integer")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        self.n_arms = n_arms
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        self._totals = np.zeros(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)

    def select(self, contexts=None):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_arms))
        means = np.where(self.counts > 0,
                         self._totals / np.maximum(self.counts, 1), 0.0)
        return int(np.argmax(means))

    def update(self, arm, context, reward):
        if not isinstance(arm, (int, np.integer)) or not 0 <= arm < self.n_arms:
            raise ValueError(f"arm must be an int in 0..{self.n_arms - 1}")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self._totals[arm] += float(reward)
        self.counts[arm] += 1


class SyntheticContextualEnv:
    """Synthetic environment: reward_k = theta_k . x_k + Gaussian noise.

    Each arm has its own true weight vector; contexts are drawn fresh
    every round, so which arm is best changes with the context.
    """

    def __init__(self, n_arms=3, dim=4, noise_std=0.1, seed=None):
        if not isinstance(n_arms, int) or n_arms <= 0:
            raise ValueError("n_arms must be a positive integer")
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if noise_std < 0:
            raise ValueError("noise_std must be non-negative")
        self.n_arms = n_arms
        self.dim = dim
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)
        self.true_thetas = self.rng.normal(0.0, 1.0, size=(n_arms, dim))

    def sample_contexts(self):
        """One fresh context vector per arm, shape (n_arms, dim)."""
        return self.rng.normal(0.0, 1.0, size=(self.n_arms, self.dim))

    def expected_rewards(self, contexts):
        """Noise-free reward of every arm for the given contexts."""
        contexts = np.asarray(contexts, dtype=float)
        if contexts.shape != (self.n_arms, self.dim):
            raise ValueError(
                f"contexts must have shape ({self.n_arms}, {self.dim})")
        return np.sum(self.true_thetas * contexts, axis=1)

    def reward(self, arm, context):
        """Noisy observed reward for pulling ``arm`` with ``context``."""
        if not isinstance(arm, (int, np.integer)) or not 0 <= arm < self.n_arms:
            raise ValueError(f"arm must be an int in 0..{self.n_arms - 1}")
        context = np.asarray(context, dtype=float).reshape(-1)
        if context.shape != (self.dim,):
            raise ValueError(f"context must have length {self.dim}")
        mean = float(self.true_thetas[arm] @ context)
        return mean + self.rng.normal(0.0, self.noise_std)


def run_bandit(agent, env, rounds):
    """Run ``agent`` in ``env`` for ``rounds`` rounds.

    Returns (total_reward, total_regret): regret is the gap between the
    best arm's expected reward and the pulled arm's expected reward,
    summed over rounds.
    """
    if not isinstance(rounds, int) or rounds <= 0:
        raise ValueError("rounds must be a positive integer")
    total_reward = 0.0
    total_regret = 0.0
    for _ in range(rounds):
        contexts = env.sample_contexts()
        arm = agent.select(contexts)
        reward = env.reward(arm, contexts[arm])
        agent.update(arm, contexts[arm], reward)
        total_reward += reward
        expected = env.expected_rewards(contexts)
        total_regret += float(np.max(expected) - expected[arm])
    return total_reward, total_regret
