"""REINFORCE policy-gradient agent (numpy only) on a small gridworld.

The agent learns a softmax policy (linear in a one-hot state encoding)
and a linear value baseline, updated from complete episodes using
discounted returns. No deep-learning framework: the policy gradient is
derived and implemented by hand.
"""

import numpy as np

__all__ = [
    "GridWorld",
    "discounted_returns",
    "PolicyGradientAgent",
]

ACTIONS = ("up", "down", "left", "right")
# (row change, col change) for up, down, left, right
_DELTAS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])


class GridWorld:
    """A small deterministic gridworld.

    The agent starts at ``start`` and must reach ``goal`` (+1 reward).
    Stepping into a pit ends the episode with -1. Every other step
    costs ``step_cost``. Episodes are capped at ``max_steps``.
    """

    def __init__(self, size=4, start=(0, 0), goal=(3, 3),
                 pits=((1, 1),), step_cost=0.01, max_steps=50):
        if not isinstance(size, int) or size < 2:
            raise ValueError(f"size must be an int >= 2, got {size!r}")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps!r}")
        for name, cell in (("start", start), ("goal", goal)):
            if (not isinstance(cell, tuple) or len(cell) != 2
                    or not all(isinstance(c, int) for c in cell)
                    or not (0 <= cell[0] < size and 0 <= cell[1] < size)):
                raise ValueError(
                    f"{name} must be an in-bounds (row, col) tuple, got {cell!r}")
        if start == goal:
            raise ValueError("start and goal must be different cells")
        pits = tuple(tuple(p) for p in pits)
        for pit in pits:
            if not (0 <= pit[0] < size and 0 <= pit[1] < size):
                raise ValueError(f"pit {pit!r} is outside the {size}x{size} grid")
            if pit in (start, goal):
                raise ValueError(f"pit {pit!r} overlaps start or goal")
        self.size = size
        self.start = start
        self.goal = goal
        self.pits = pits
        self.step_cost = float(step_cost)
        self.max_steps = max_steps
        self.n_states = size * size
        self.n_actions = 4
        self.state = start
        self.steps = 0

    def state_index(self, cell=None):
        """Flattened index of a cell (default: the current cell)."""
        cell = self.state if cell is None else cell
        return cell[0] * self.size + cell[1]

    def reset(self):
        """Start a new episode; returns the start-state index."""
        self.state = self.start
        self.steps = 0
        return self.state_index()

    def step(self, action):
        """Take an action (0=up, 1=down, 2=left, 3=right).

        Returns (next_state, reward, done). Moves that would leave the
        grid keep the agent in place (and still cost a step).
        """
        if not isinstance(action, (int, np.integer)) or not 0 <= action < 4:
            raise ValueError(f"action must be an int in [0, 4), got {action!r}")
        if self.steps >= self.max_steps:
            raise ValueError("episode is over; call reset() before stepping")
        r, c = self.state
        dr, dc = _DELTAS[action]
        nr = min(max(r + dr, 0), self.size - 1)
        nc = min(max(c + dc, 0), self.size - 1)
        self.state = (nr, nc)
        self.steps += 1
        if self.state == self.goal:
            return self.state_index(), 1.0, True
        if self.state in self.pits:
            return self.state_index(), -1.0, True
        done = self.steps >= self.max_steps
        return self.state_index(), -self.step_cost, done


def discounted_returns(rewards, gamma):
    """Return-to-go G_t = sum_k gamma^k * r_{t+k} for each step t."""
    rewards = np.asarray(rewards, dtype=float)
    if rewards.ndim != 1:
        raise ValueError(f"rewards must be 1-D, got shape {rewards.shape}")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma!r}")
    G = np.zeros_like(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        G[t] = running
    return G


class PolicyGradientAgent:
    """REINFORCE agent with a linear softmax policy and value baseline.

    Policy: pi(a|s) = softmax(W @ onehot(s)); baseline: V(s) = v . onehot(s).
    """

    def __init__(self, n_states, n_actions=4, lr=0.05, baseline_lr=0.05,
                 gamma=0.99, seed=0):
        if not isinstance(n_states, int) or n_states <= 0:
            raise ValueError(f"n_states must be a positive int, got {n_states!r}")
        if not isinstance(n_actions, int) or n_actions <= 0:
            raise ValueError(f"n_actions must be a positive int, got {n_actions!r}")
        if lr <= 0 or baseline_lr <= 0:
            raise ValueError("learning rates must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma!r}")
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = float(lr)
        self.baseline_lr = float(baseline_lr)
        self.gamma = float(gamma)
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.1, size=(n_actions, n_states))
        self.v = np.zeros(n_states)
        self.rng = np.random.default_rng(seed + 1)

    def action_probs(self, state):
        """Softmax action probabilities for a state index."""
        if not isinstance(state, (int, np.integer)) or not 0 <= state < self.n_states:
            raise ValueError(
                f"state must be an int in [0, {self.n_states}), got {state!r}")
        logits = self.W[:, state]
        logits = logits - logits.max()
        exp = np.exp(logits)
        return exp / exp.sum()

    def value(self, state):
        """Baseline value estimate V(s)."""
        if not isinstance(state, (int, np.integer)) or not 0 <= state < self.n_states:
            raise ValueError(
                f"state must be an int in [0, {self.n_states}), got {state!r}")
        return float(self.v[state])

    def act(self, state):
        """Sample an action from the policy."""
        return int(self.rng.choice(self.n_actions, p=self.action_probs(state)))

    def greedy_action(self, state):
        """Highest-probability action (used for evaluation)."""
        return int(np.argmax(self.action_probs(state)))

    def update(self, states, actions, rewards):
        """One REINFORCE update from a completed episode.

        states/actions/rewards are per-step lists; rewards has one entry
        per step. Uses the baseline to reduce variance.
        """
        states = np.asarray(states, dtype=int)
        actions = np.asarray(actions, dtype=int)
        rewards = np.asarray(rewards, dtype=float)
        if not (len(states) == len(actions) == len(rewards)):
            raise ValueError(
                f"states, actions and rewards must have equal length, got "
                f"{len(states)}, {len(actions)}, {len(rewards)}")
        if len(states) == 0:
            raise ValueError("cannot update from an empty episode")
        if np.any(actions < 0) or np.any(actions >= self.n_actions):
            raise ValueError("actions contain an out-of-range action")
        G = discounted_returns(rewards, self.gamma)
        for t in range(len(states)):
            s, a = int(states[t]), int(actions[t])
            advantage = G[t] - self.v[s]
            # grad log pi(a|s) for a linear softmax policy is
            # (onehot(a) - pi(.|s)) in the action direction, one-hot in s.
            probs = self.action_probs(s)
            grad = -probs
            grad[a] += 1.0
            self.W[:, s] += self.lr * advantage * grad
            # baseline: gradient step on (G_t - V(s))^2
            self.v[s] += self.baseline_lr * advantage

    def train(self, env, episodes, seed=None):
        """Train for ``episodes`` episodes; returns per-episode returns.

        ``env`` must expose reset()/step() and ``n_states``.
        """
        if episodes <= 0:
            raise ValueError(f"episodes must be positive, got {episodes!r}")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        returns = []
        for _ in range(episodes):
            state = env.reset()
            states, actions, rewards = [], [], []
            done = False
            while not done:
                action = self.act(state)
                next_state, reward, done = env.step(action)
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                state = next_state
            self.update(states, actions, rewards)
            returns.append(float(np.sum(rewards)))
        return returns

    def evaluate(self, env, episodes=50, greedy=True):
        """Success rate (fraction of episodes reaching the goal).

        Success is judged by the undiscounted return being positive
        (goal +1 outweighs step costs; a pit gives -1).
        """
        successes = 0
        for _ in range(episodes):
            state = env.reset()
            total = 0.0
            done = False
            while not done:
                action = (self.greedy_action(state) if greedy
                          else self.act(state))
                state, reward, done = env.step(action)
                total += reward
            if total > 0:
                successes += 1
        return successes / episodes
