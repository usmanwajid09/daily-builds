# q_learning

Tabular Q-learning agent that learns the shortest route through a 4x4
gridworld from scratch — no model of the environment, just trial, error,
and the Bellman update `Q(s,a) += alpha * (r + gamma * max Q(s',.) - Q(s,a))`.

- `GridWorld` — deterministic grid with a start cell, a goal cell (+10),
  walls, and −1 per step. Bumping into a wall or the edge leaves the agent
  in place. `step(action)` returns `(next_state, reward, done)`.
- `QLearningAgent` — epsilon-greedy tabular agent with `train()`,
  `greedy_policy()`, `greedy_path()`, and `evaluate()` (greedy success rate).
- `shortest_path_length()` — BFS reference for the optimal path length.

## Run

```bash
python q_learning/demo.py
```

## Demo output

Trains for 2000 episodes on a 4x4 grid with walls at (1, 1) and (2, 1):

```text
Grid: 4x4, start (0, 0), goal (3, 3), walls [(1, 1), (2, 1)]
Shortest possible path: 6 steps
Success rate before training: 0.00
Mean reward, first 100 episodes: 1.41
Mean reward, last 100 episodes:  4.98
Success rate after training: 1.00
Greedy path reaches goal: True
Greedy path (6 steps): [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3)]
Greedy policy (u=up, r=right, d=down, l=left, G=goal, #=wall):
  d r d d
  d # r d
  d # d d
  r r r G
```

The agent goes from never reaching the goal to a 100% success rate, and
its greedy path is exactly the 6-step shortest path.

## Tests

```bash
python -m pytest tests/test_q_learning.py -v
```
