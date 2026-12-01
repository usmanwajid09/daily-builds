# value_iteration

Exact dynamic-programming solvers for a gridworld MDP: value iteration
and policy iteration. Both use the known transition model (no sampling)
and must agree on the optimal policy and optimal values — the demo
checks exactly that.

- `GridworldMDP` — the 4x4 grid as an explicit MDP: states are flattened
  cell indices, `transitions(state, action)` returns
  `(probability, next_state, reward, done)` triples, the goal is
  absorbing, and every non-goal step costs −1.
- `value_iteration()` — repeatedly applies the Bellman optimality update
  `V(s) = max_a sum P(s'|s,a) * (r + gamma * V(s'))` until the largest
  change drops below `theta`; returns `(values, policy, n_sweeps)`.
- `policy_iteration()` — alternates exact policy evaluation
  (`policy_evaluation()`) with greedy improvement until the policy stops
  changing; returns `(values, policy, n_rounds)`.
- `greedy_policy()` — greedy action per state for a value function.
- `follow_policy()` / `shortest_path_length()` — roll out a policy from
  the start, and a BFS reference for the optimal path length.

## Run

```bash
python value_iteration/demo.py
```

## Demo output

Solves a 4x4 grid with walls at (1, 1) and (2, 1), gamma 0.99:

```text
Grid: 4x4, start (0, 0), goal (3, 3), walls [(1, 1), (2, 1)]
Shortest possible path: 6 steps
Value iteration converged in 7 sweeps
Optimal value of start state: 4.6089
Optimal values V*(s):
    4.61   5.67   6.73   7.81
    5.67      #   7.81   8.90
    6.73      #   8.90  10.00
    7.81   8.90  10.00   0.00
Optimal policy (u=up, r=right, d=down, l=left, G=goal, #=wall):
  r r r d
  d # r d
  d # r d
  r r r G
Policy iteration converged in 7 rounds
Policies agree: True
Max |V_vi - V_pi|: 0.00e+00
Policy path reaches goal: True
Policy path (6 steps): [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3)]
Value iteration and policy iteration agree: the exact optimal policy is the 6-step shortest route to the goal.
```

The start state's optimal value 4.6089 matches the hand-computed
`-sum(gamma^0..4) + 10*gamma^5` exactly, and both algorithms produce
the identical optimal policy.

## Tests

```bash
python -m pytest tests/test_value_iteration.py -v
```
