"""SARSA agent for a small gridworld.

SARSA is on-policy temporal-difference control: unlike Q-learning, which
updates towards the best next action (``max Q(s', .)``), SARSA updates
towards the action the agent will actually take next, so it learns the
value of the policy it is following (including its exploration)::

    Q(s, a) += alpha * (r + gamma * Q(s', a') - Q(s, a))

With epsilon decaying to a small value the learned policy still converges
to (near-)optimal behaviour on this gridworld, but along the way SARSA is
more cautious than Q-learning: it accounts for the cost of its own
exploration instead of assuming it will always act greedily.
"""

import numpy as np

# Action ids: 0 = up, 1 = right, 2 = down, 3 = left.
ACTIONS = ("up", "right", "down", "left")
_DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class GridWorld:
    """Deterministic gridworld with walls, a start cell and a goal cell."""

    def __init__(self, rows=4, cols=4, start=(0, 0), goal=(3, 3), walls=()):
        if not isinstance(rows, int) or not isinstance(cols, int):
            raise TypeError("rows and cols must be integers")
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive")
        for name, cell in (("start", start), ("goal", goal)):
            if len(cell) != 2 or not all(isinstance(v, int) for v in cell):
                raise TypeError(f"{name} must be a (row, col) pair of ints")
            if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
                raise ValueError(f"{name} {cell} is outside the {rows}x{cols} grid")
        walls = tuple(tuple(w) for w in walls)
        for wall in walls:
            if len(wall) != 2 or not all(isinstance(v, int) for v in wall):
                raise TypeError("each wall must be a (row, col) pair of ints")
            if not (0 <= wall[0] < rows and 0 <= wall[1] < cols):
                raise ValueError(f"wall {wall} is outside the grid")
        if start in walls:
            raise ValueError("start cell cannot be a wall")
        if goal in walls:
            raise ValueError("goal cell cannot be a wall")
        if start == goal:
            raise ValueError("start and goal must be different cells")
        self.rows = rows
        self.cols = cols
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.walls = frozenset(walls)
        self.state = self.start

    @property
    def n_states(self):
        return self.rows * self.cols

    @property
    def n_actions(self):
        return 4

    def state_index(self, cell):
        """Flatten a (row, col) cell to a state index."""
        if len(cell) != 2:
            raise ValueError("cell must be a (row, col) pair")
        r, c = cell
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise ValueError(f"cell {cell} is outside the grid")
        return r * self.cols + c

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        """Take one step. Returns (next_state, reward, done)."""
        if not isinstance(action, (int, np.integer)) or action not in (0, 1, 2, 3):
            raise ValueError("action must be an int in 0..3 (up, right, down, left)")
        dr, dc = _DELTAS[action]
        nxt = (self.state[0] + dr, self.state[1] + dc)
        if (not (0 <= nxt[0] < self.rows and 0 <= nxt[1] < self.cols)
                or nxt in self.walls):
            nxt = self.state  # bump into a wall: stay put
        self.state = nxt
        if nxt == self.goal:
            return nxt, 10.0, True
        return nxt, -1.0, False


class SARSAAgent:
    """Tabular SARSA agent with an epsilon-greedy policy."""

    def __init__(self, env, alpha=0.1, gamma=0.99, epsilon=0.2, seed=None):
        if not isinstance(env, GridWorld):
            raise TypeError("env must be a GridWorld")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        self.env = env
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((env.n_states, env.n_actions))

    def choose_action(self, state, epsilon=None):
        """Epsilon-greedy action choice for a (row, col) state."""
        eps = self.epsilon if epsilon is None else epsilon
        if not 0 <= eps <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.env.n_actions))
        return int(np.argmax(self.q_table[self.env.state_index(state)]))

    def update(self, state, action, reward, next_state, next_action, done):
        """One SARSA update.

        ``next_action`` is the action actually taken in ``next_state``
        (None when ``done`` is True). Returns the absolute TD error.
        """
        if action not in (0, 1, 2, 3):
            raise ValueError("action must be an int in 0..3")
        if not done and next_action not in (0, 1, 2, 3):
            raise ValueError("next_action must be an int in 0..3 when not done")
        s = self.env.state_index(state)
        s2 = self.env.state_index(next_state)
        target = float(reward)
        if not done:
            target += self.gamma * float(self.q_table[s2, next_action])
        td_error = target - self.q_table[s, action]
        self.q_table[s, action] += self.alpha * td_error
        return abs(float(td_error))

    def train(self, episodes, max_steps=100, epsilon_decay=1.0, min_epsilon=0.0):
        """Train for ``episodes`` episodes. Returns per-episode total rewards."""
        if not isinstance(episodes, int) or episodes <= 0:
            raise ValueError("episodes must be a positive integer")
        if not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")
        if not 0 <= min_epsilon <= 1:
            raise ValueError("min_epsilon must be in [0, 1]")
        rewards = []
        eps = self.epsilon
        for _ in range(episodes):
            state = self.env.reset()
            action = self.choose_action(state, epsilon=eps)
            total = 0.0
            for _ in range(max_steps):
                next_state, reward, done = self.env.step(action)
                next_action = None if done else self.choose_action(next_state, epsilon=eps)
                self.update(state, action, reward, next_state, next_action, done)
                total += reward
                state, action = next_state, next_action
                if done:
                    break
            rewards.append(total)
            eps = max(min_epsilon, eps * epsilon_decay)
        self.epsilon = eps
        return rewards

    def greedy_policy(self):
        """Best action (0..3) for every state, as a rows x cols array."""
        return np.argmax(self.q_table, axis=1).reshape(self.env.rows, self.env.cols)

    def greedy_path(self, max_steps=100):
        """Cells visited by following the greedy policy from the start.

        Returns (path, reached_goal). ``path`` always starts at the start cell.
        """
        path = [self.env.start]
        state = self.env.reset()
        for _ in range(max_steps):
            action = self.choose_action(state, epsilon=0.0)
            state, _, done = self.env.step(action)
            path.append(state)
            if done:
                return path, True
        return path, False

    def evaluate(self, episodes=100, max_steps=100):
        """Success rate of the greedy policy over ``episodes`` rollouts."""
        if not isinstance(episodes, int) or episodes <= 0:
            raise ValueError("episodes must be a positive integer")
        successes = 0
        for _ in range(episodes):
            _, reached = self.greedy_path(max_steps=max_steps)
            successes += int(reached)
        return successes / episodes


def shortest_path_length(env):
    """Shortest start-to-goal length in steps (BFS), or None if unreachable."""
    from collections import deque

    seen = {env.start}
    queue = deque([(env.start, 0)])
    while queue:
        cell, dist = queue.popleft()
        if cell == env.goal:
            return dist
        for dr, dc in _DELTAS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if (0 <= nxt[0] < env.rows and 0 <= nxt[1] < env.cols
                    and nxt not in env.walls and nxt not in seen):
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None
