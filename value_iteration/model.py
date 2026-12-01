"""MDP value iteration and policy iteration on a small gridworld.

Both algorithms solve the gridworld exactly using the known transition
model — no sampling, no trial and error:

* Value iteration repeatedly applies the Bellman optimality update
  ``V(s) = max_a sum P(s'|s,a) * (r + gamma * V(s'))`` until the values
  stop changing, then extracts the greedy policy.
* Policy iteration alternates between evaluating the current policy
  (solving its Bellman equations) and greedily improving it, until the
  policy stops changing.

On a deterministic gridworld the two must agree on the optimal policy
and on the optimal value of every state, which the demo checks.
"""

import numpy as np

# Action ids: 0 = up, 1 = right, 2 = down, 3 = left.
ACTIONS = ("up", "right", "down", "left")
_DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class GridworldMDP:
    """Deterministic gridworld as an explicit Markov decision process.

    States are flattened cell indices (``row * cols + col``). From a state,
    each action leads to exactly one next state with probability 1: the
    neighbouring cell, or the same cell when the move hits a wall or the
    grid edge. Entering the goal gives +10 and ends the episode; every
    other step costs -1. The goal is absorbing: from it every action
    stays in place with reward 0.
    """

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
        self.start_state = self.state_index(self.start)
        self.goal_state = self.state_index(self.goal)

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

    def cell(self, state):
        """State index back to a (row, col) cell."""
        if not isinstance(state, (int, np.integer)) or not 0 <= state < self.n_states:
            raise ValueError(f"state must be an int in 0..{self.n_states - 1}")
        return (state // self.cols, state % self.cols)

    def transitions(self, state, action):
        """List of (probability, next_state, reward, done) for (state, action)."""
        if not isinstance(state, (int, np.integer)) or not 0 <= state < self.n_states:
            raise ValueError(f"state must be an int in 0..{self.n_states - 1}")
        if action not in (0, 1, 2, 3):
            raise ValueError("action must be an int in 0..3 (up, right, down, left)")
        if state == self.goal_state:
            return [(1.0, state, 0.0, True)]
        r, c = self.cell(state)
        dr, dc = _DELTAS[action]
        nxt = (r + dr, c + dc)
        if (not (0 <= nxt[0] < self.rows and 0 <= nxt[1] < self.cols)
                or nxt in self.walls):
            nxt = (r, c)
        if nxt == self.goal:
            return [(1.0, self.goal_state, 10.0, True)]
        return [(1.0, self.state_index(nxt), -1.0, False)]

    def is_terminal(self, state):
        return state == self.goal_state


def _action_values(mdp, values, gamma):
    """Q(s, a) for every state and action under value function ``values``."""
    q = np.zeros((mdp.n_states, mdp.n_actions))
    for s in range(mdp.n_states):
        for a in range(mdp.n_actions):
            total = 0.0
            for prob, s2, reward, done in mdp.transitions(s, a):
                total += prob * (reward + (0.0 if done else gamma * values[s2]))
            q[s, a] = total
    return q


def value_iteration(mdp, gamma=0.99, theta=1e-6, max_iterations=10000):
    """Run value iteration. Returns (values, policy, n_iterations).

    ``values`` is the optimal value V*(s) per state, ``policy`` the greedy
    action (0..3) per state. Converges when the largest value change in a
    sweep drops below ``theta``.
    """
    if not isinstance(mdp, GridworldMDP):
        raise TypeError("mdp must be a GridworldMDP")
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    if theta <= 0:
        raise ValueError("theta must be positive")
    if not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")
    values = np.zeros(mdp.n_states)
    for iteration in range(1, max_iterations + 1):
        q = _action_values(mdp, values, gamma)
        new_values = np.max(q, axis=1)
        new_values[mdp.goal_state] = 0.0
        delta = float(np.max(np.abs(new_values - values)))
        values = new_values
        if delta < theta:
            policy = greedy_policy(mdp, values, gamma)
            return values, policy, iteration
    raise RuntimeError(f"value iteration did not converge in {max_iterations} sweeps")


def greedy_policy(mdp, values, gamma=0.99):
    """Greedy action (0..3) per state for a value function."""
    if not isinstance(mdp, GridworldMDP):
        raise TypeError("mdp must be a GridworldMDP")
    q = _action_values(mdp, values, gamma)
    return np.argmax(q, axis=1)


def policy_evaluation(mdp, policy, gamma=0.99, theta=1e-6, max_iterations=10000):
    """Exact value of a fixed policy by iterative Bellman evaluation."""
    if not isinstance(mdp, GridworldMDP):
        raise TypeError("mdp must be a GridworldMDP")
    if len(policy) != mdp.n_states:
        raise ValueError("policy must have one action per state")
    if any(a not in (0, 1, 2, 3) for a in policy):
        raise ValueError("policy actions must be ints in 0..3")
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    if theta <= 0:
        raise ValueError("theta must be positive")
    values = np.zeros(mdp.n_states)
    for _ in range(max_iterations):
        new_values = np.zeros(mdp.n_states)
        for s in range(mdp.n_states):
            total = 0.0
            for prob, s2, reward, done in mdp.transitions(s, int(policy[s])):
                total += prob * (reward + (0.0 if done else gamma * values[s2]))
            new_values[s] = total
        new_values[mdp.goal_state] = 0.0
        delta = float(np.max(np.abs(new_values - values)))
        values = new_values
        if delta < theta:
            return values
    raise RuntimeError("policy evaluation did not converge")


def policy_iteration(mdp, gamma=0.99, theta=1e-6, max_iterations=100):
    """Run policy iteration. Returns (values, policy, n_iterations)."""
    if not isinstance(mdp, GridworldMDP):
        raise TypeError("mdp must be a GridworldMDP")
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    if theta <= 0:
        raise ValueError("theta must be positive")
    policy = np.zeros(mdp.n_states, dtype=int)  # start: always "up"
    for iteration in range(1, max_iterations + 1):
        values = policy_evaluation(mdp, policy, gamma=gamma, theta=theta)
        new_policy = greedy_policy(mdp, values, gamma)
        if np.array_equal(new_policy, policy):
            return values, policy, iteration
        policy = new_policy
    raise RuntimeError(f"policy iteration did not converge in {max_iterations} rounds")


def follow_policy(mdp, policy, max_steps=100):
    """Cells visited from the start under ``policy``. Returns (path, reached)."""
    if len(policy) != mdp.n_states:
        raise ValueError("policy must have one action per state")
    path = [mdp.start]
    state = mdp.start_state
    for _ in range(max_steps):
        if mdp.is_terminal(state):
            return path, True
        state = mdp.transitions(state, int(policy[state]))[0][1]
        path.append(mdp.cell(state))
        if mdp.is_terminal(state):
            return path, True
    return path, False


def shortest_path_length(mdp):
    """Shortest start-to-goal length in steps (BFS), or None if unreachable."""
    from collections import deque

    seen = {mdp.start}
    queue = deque([(mdp.start, 0)])
    while queue:
        cell, dist = queue.popleft()
        if cell == mdp.goal:
            return dist
        for dr, dc in _DELTAS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if (0 <= nxt[0] < mdp.rows and 0 <= nxt[1] < mdp.cols
                    and nxt not in mdp.walls and nxt not in seen):
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None
