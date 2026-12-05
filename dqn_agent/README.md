# Deep Q-Network Agent (from scratch)

A DQN agent that learns to navigate a gridworld, built entirely with
numpy — no deep-learning framework. The Q-network is a small MLP
trained with experience replay and a separate target network.

## How it works

- **GridWorld**: a deterministic grid (free cells, walls, one goal).
  Each step costs -0.1, bumping a wall costs -1, reaching the goal
  gives +10. States are one-hot cell encodings; actions are up/down/
  left/right.
- **Q-network**: a 2-hidden-layer ReLU MLP mapping a state to Q-values
  for each action, trained by backpropagation written by hand.
- **Experience replay**: transitions are stored in a circular buffer
  and sampled in random batches, breaking the correlation between
  consecutive steps.
- **Target network**: a frozen copy of the Q-network supplies the
  bootstrapped target `r + gamma * max_a' Q_target(s', a')`; it is
  refreshed every `target_update` gradient steps, which stabilises
  training.
- **Exploration**: epsilon-greedy, decaying from 1.0 to 0.05.

## Usage

```bash
python dqn_agent/demo.py
pytest tests/test_dqn_agent.py
```

## Example output

```
Success rate before training: 0.00
Success rate after 300 episodes: 1.00
Mean return, first 50 episodes: -9.45
Mean return, last 50 episodes: 9.08
Greedy path from start (8 steps): [(0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (4, 4)]
```

Only numpy and the Python standard library are used.
