"""Deep Q-Network (DQN) from scratch with a numpy MLP.

Learns to navigate a small gridworld: an agent starts in one corner and
must reach the goal while avoiding walls. The network is a small
multi-layer perceptron trained with experience replay and a separate
target network (Mnih et al., 2015), implemented entirely in numpy.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Gridworld environment
# ---------------------------------------------------------------------------

class GridWorld:
    """Deterministic gridworld.

    Cells: 0 = free, 1 = wall, 2 = goal. The agent starts at ``start``
    and each step costs -0.1; reaching the goal gives +10 and ends the
    episode. Bumping into a wall or the edge leaves the agent in place
    and costs -1. Actions: 0=up, 1=down, 2=left, 3=right.
    """

    ACTIONS = [( -1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(self, size=5, walls=(), start=(0, 0), goal=None,
                 max_steps=50):
        if size < 2:
            raise ValueError(f"size must be >= 2, got {size!r}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps!r}")
        self.size = int(size)
        self.walls = set()
        for w in walls:
            if not (isinstance(w, tuple) and len(w) == 2):
                raise ValueError(f"walls must be (row, col) tuples, got {w!r}")
            if not (0 <= w[0] < size and 0 <= w[1] < size):
                raise ValueError(f"wall {w!r} is outside the {size}x{size} grid")
            self.walls.add(w)
        self.start = tuple(start)
        self.goal = tuple(goal) if goal is not None else (size - 1, size - 1)
        if self.start in self.walls or self.goal in self.walls:
            raise ValueError("start and goal must not be walls")
        if self.start == self.goal:
            raise ValueError("start and goal must differ")
        self.max_steps = int(max_steps)
        self.state = self.start
        self.steps = 0

    @property
    def n_states(self):
        return self.size * self.size

    @property
    def n_actions(self):
        return 4

    def reset(self):
        self.state = self.start
        self.steps = 0
        return self._encode(self.state)

    def _encode(self, pos):
        one_hot = np.zeros(self.n_states, dtype=float)
        one_hot[pos[0] * self.size + pos[1]] = 1.0
        return one_hot

    def step(self, action):
        if action not in (0, 1, 2, 3):
            raise ValueError(f"action must be 0..3, got {action!r}")
        dr, dc = self.ACTIONS[action]
        nxt = (self.state[0] + dr, self.state[1] + dc)
        if (nxt[0] < 0 or nxt[0] >= self.size or nxt[1] < 0
                or nxt[1] >= self.size or nxt in self.walls):
            nxt = self.state
            reward = -1.0
        else:
            reward = -0.1
        self.state = nxt
        self.steps += 1
        done = False
        if nxt == self.goal:
            reward = 10.0
            done = True
        elif self.steps >= self.max_steps:
            done = True
        return self._encode(nxt), reward, done


# ---------------------------------------------------------------------------
# Numpy MLP (Q-network)
# ---------------------------------------------------------------------------

class MLP:
    """Two-hidden-layer ReLU network: state -> Q-values per action."""

    def __init__(self, input_dim, hidden_dim, output_dim, seed=None):
        if input_dim < 1 or hidden_dim < 1 or output_dim < 1:
            raise ValueError("MLP dimensions must be >= 1")
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / input_dim),
                             size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_dim),
                             size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim)
        self.W3 = rng.normal(0, np.sqrt(2.0 / hidden_dim),
                             size=(hidden_dim, output_dim))
        self.b3 = np.zeros(output_dim)

    def forward(self, x):
        single = x.ndim == 1
        X = np.atleast_2d(x)
        h1 = np.maximum(0, X @ self.W1 + self.b1)
        h2 = np.maximum(0, h1 @ self.W2 + self.b2)
        out = h2 @ self.W3 + self.b3
        cache = (X, h1, h2)
        return (out[0] if single else out), cache

    def copy(self):
        other = MLP.__new__(MLP)
        for name in ("W1", "b1", "W2", "b2", "W3", "b3"):
            setattr(other, name, getattr(self, name).copy())
        return other

    def train_step(self, x, target_q, lr):
        """One SGD step on MSE between Q(x) and target_q (batch)."""
        q, (X, h1, h2) = self.forward(x)
        n = X.shape[0]
        d_out = 2.0 * (q - target_q) / (q.size)
        dW3 = h2.T @ d_out
        db3 = d_out.sum(axis=0)
        dh2 = d_out @ self.W3.T
        dh2[h2 <= 0] = 0
        dW2 = h1.T @ dh2
        db2 = dh2.sum(axis=0)
        dh1 = dh2 @ self.W2.T
        dh1[h1 <= 0] = 0
        dW1 = X.T @ dh1
        db1 = dh1.sum(axis=0)
        for name, grad in (("W1", dW1), ("b1", db1), ("W2", dW2),
                           ("b2", db2), ("W3", dW3), ("b3", db3)):
            param = getattr(self, name)
            # Clip gradients to keep training stable.
            g = np.clip(grad, -5.0, 5.0)
            setattr(self, name, param - lr * g)
        return float(np.mean((q - target_q) ** 2))


# ---------------------------------------------------------------------------
# Replay buffer + DQN agent
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s', done) transitions."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity!r}")
        self.capacity = int(capacity)
        self.buffer = []

    def add(self, transition):
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(transition)

    def sample(self, batch_size, rng):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"buffer has {len(self.buffer)} transitions, cannot sample "
                f"batch of {batch_size}")
        idx = rng.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch], dtype=float)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN agent with experience replay and a target network.

    Parameters
    ----------
    n_states, n_actions : int
        Sizes of the state (one-hot) and action spaces.
    hidden_dim : int
        Width of the MLP hidden layers.
    lr : float
        Learning rate. gamma : float
        Discount factor in [0, 1].
    epsilon : float
        Exploration rate for the epsilon-greedy policy.
    buffer_capacity, batch_size : int
        Replay buffer size and training batch size.
    target_update : int
        Copy the online network to the target network every N updates.
    seed : int or None
    """

    def __init__(self, n_states, n_actions, hidden_dim=64, lr=0.01,
                 gamma=0.99, epsilon=0.1, buffer_capacity=2000,
                 batch_size=32, target_update=10, seed=None):
        if gamma < 0 or gamma > 1:
            raise ValueError(f"gamma must be in [0, 1], got {gamma!r}")
        if not 0 <= epsilon <= 1:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}")
        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr!r}")
        if batch_size < 1 or target_update < 1:
            raise ValueError("batch_size and target_update must be >= 1")
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.batch_size = int(batch_size)
        self.target_update = int(target_update)
        self.lr = float(lr)
        self.rng = np.random.default_rng(seed)
        self.q_net = MLP(n_states, hidden_dim, n_actions, seed=seed)
        self.target_net = self.q_net.copy()
        self.buffer = ReplayBuffer(buffer_capacity)
        self.updates = 0

    def act(self, state, epsilon=None):
        """Epsilon-greedy action for a one-hot state vector."""
        state = np.asarray(state, dtype=float)
        if state.shape != (self.n_states,):
            raise ValueError(f"state must have shape ({self.n_states},), "
                             f"got {state.shape}")
        eps = self.epsilon if epsilon is None else float(epsilon)
        if not 0 <= eps <= 1:
            raise ValueError(f"epsilon must be in [0, 1], got {eps!r}")
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        q, _ = self.q_net.forward(state)
        return int(np.argmax(q))

    def remember(self, state, action, reward, next_state, done):
        self.buffer.add((np.asarray(state, dtype=float), int(action),
                         float(reward), np.asarray(next_state, dtype=float),
                         bool(done)))

    def learn(self):
        """One gradient step on a sampled batch. Returns the loss."""
        states, actions, rewards, next_states, dones = \
            self.buffer.sample(self.batch_size, self.rng)
        q_next, _ = self.target_net.forward(next_states)
        target = rewards + self.gamma * (1 - dones) * np.max(q_next, axis=1)
        q, _ = self.q_net.forward(states)
        q_target = q.copy()
        q_target[np.arange(len(actions)), actions] = target
        loss = self.q_net.train_step(states, q_target, self.lr)
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.target_net = self.q_net.copy()
        return loss

    def train(self, env, episodes, epsilon_start=1.0, epsilon_end=0.05,
              epsilon_decay=0.995, verbose=False):
        """Train in the env. Returns list of episode returns."""
        if episodes < 1:
            raise ValueError(f"episodes must be >= 1, got {episodes!r}")
        eps = float(epsilon_start)
        returns = []
        for ep in range(episodes):
            state = env.reset()
            total = 0.0
            done = False
            while not done:
                action = self.act(state, epsilon=eps)
                next_state, reward, done = env.step(action)
                self.remember(state, action, reward, next_state, done)
                state = next_state
                total += reward
                if len(self.buffer) >= self.batch_size:
                    self.learn()
            returns.append(total)
            eps = max(float(epsilon_end), eps * float(epsilon_decay))
            if verbose and (ep + 1) % 50 == 0:
                recent = np.mean(returns[-50:])
                print(f"  episode {ep + 1}: mean return (last 50) "
                      f"{recent:.2f}, epsilon {eps:.3f}")
        return returns

    def evaluate(self, env, episodes=50):
        """Success rate (fraction of episodes reaching the goal) with a
        greedy policy."""
        if episodes < 1:
            raise ValueError(f"episodes must be >= 1, got {episodes!r}")
        successes = 0
        for _ in range(episodes):
            state = env.reset()
            done = False
            while not done:
                action = self.act(state, epsilon=0.0)
                state, reward, done = env.step(action)
                if done and reward >= 10.0:
                    successes += 1
        return successes / episodes
