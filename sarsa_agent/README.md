# sarsa_agent

SARSA (State–Action–Reward–State–Action) agent that learns the shortest
route through a 4x4 gridworld from scratch. SARSA is on-policy
temporal-difference control: it updates towards the action the agent
will actually take next, `Q(s,a) += alpha * (r + gamma * Q(s',a') - Q(s,a))`,
instead of Q-learning's off-policy `max Q(s',.)`. Its learned values
therefore price in the cost of its own exploration.

- `GridWorld` — deterministic grid with a start cell, a goal cell (+10),
  walls, and −1 per step. Bumping into a wall or the edge leaves the agent
  in place. `step(action)` returns `(next_state, reward, done)`.
- `SARSAAgent` — epsilon-greedy tabular agent with `train()`,
  `greedy_policy()`, `greedy_path()`, and `evaluate()` (greedy success rate).
  `update()` takes the next action actually chosen, which is what makes
  it on-policy.
- `shortest_path_length()` — BFS reference for the optimal path length.

## Run

```bash
python sarsa_agent/demo.py
```

## Demo output

Trains SARSA for 2000 episodes on a 4x4 grid with walls at (1, 1) and
(2, 1), then trains a Q-learning baseline on the same grid and budget:

```text
Grid: 4x4, start (0, 0), goal (3, 3), walls [(1, 1), (2, 1)]
Shortest possible path: 6 steps
SARSA success rate before training: 0.00
SARSA mean reward, first 100 episodes: 1.21
SARSA mean reward, last 100 episodes:  4.96
SARSA success rate after training: 1.00
SARSA greedy path reaches goal: True
SARSA greedy path (6 steps): [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3)]
SARSA greedy policy (u=up, r=right, d=down, l=left, G=goal, #=wall):
  r r r d
  d # r d
  d # d d
  r r r G
Q-learning mean reward, last 100 episodes: 4.89
Q-learning success rate after training: 1.00
Q-learning greedy path (6 steps): [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 3), (3, 3)] reaches goal: True
Both agents learn the optimal 6-step route; SARSA's on-policy updates price in its own exploration, Q-learning's off-policy update assumes greedy play.
```

Both agents go from never reaching the goal to a 100% success rate with
the optimal 6-step path — SARSA gets there while accounting for its own
exploration, Q-learning by assuming greedy play.

## Tests

```bash
python -m pytest tests/test_sarsa_agent.py -v
```
