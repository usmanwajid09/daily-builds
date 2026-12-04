# policy_gradient

A **REINFORCE** policy-gradient agent, built from scratch with numpy
only, learning to navigate a small gridworld.

## What it does

- **`GridWorld`**: a deterministic 4×4 grid (configurable size). Start
  cell, goal cell (+1 reward), pits (−1, episode ends), a small cost
  per step, and a step cap. Moves that would leave the grid keep the
  agent in place.
- **Softmax policy**: `π(a|s) = softmax(W · onehot(s))` — a linear
  policy over one-hot state features, sampled during training and
  argmaxed for evaluation.
- **REINFORCE update**: after each episode, discounted returns
  `G_t = Σ γᵏ r_{t+k}` are computed and the policy is moved along
  `∇ log π(a_t|s_t) · (G_t − V(s_t))`.
- **Baseline**: a learned linear value function `V(s)` subtracted from
  the return to reduce gradient variance, trained on the same returns.

## How to run

```bash
python policy_gradient/demo.py
python -m pytest tests/test_policy_gradient.py -v
```

## Example output

```
Success rate before training (greedy): 0.00
Mean return, first 100 episodes: +0.036
Mean return, last 100 episodes:  +0.916
Success rate after training (greedy):  1.00
Learned greedy policy (arrows show the best action per cell):
  v < v v
  v X ^ >
  > v v v
  > > > G
```

## Notes

- `GridWorld.step` raises `ValueError` for out-of-range actions and for
  stepping after an episode has ended — call `reset()` first.
- Training is stochastic; the demo is seeded, so its numbers are
  reproducible.
