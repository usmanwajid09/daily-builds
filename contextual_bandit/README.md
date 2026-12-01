# contextual_bandit

Contextual bandit with LinUCB (linear upper confidence bound), plus a
context-blind epsilon-greedy baseline. Each round a fresh feature
vector arrives for every arm and the reward is (approximately) a linear
function of the chosen arm's context, so which arm is best changes
with the context.

- `LinUCB` — per arm, a ridge regression of past contexts onto rewards
  (`theta_k = A_k^-1 b_k`), and picks the arm maximising
  `theta_k . x + alpha * sqrt(x^T A_k^-1 x)`. The second term is the
  exploration bonus: arms are explored exactly where the model is
  uncertain. `select(contexts)`, `update(arm, context, reward)`,
  `ucb_scores(contexts)`, `theta(arm)`.
- `EpsilonGreedyBandit` — baseline that ignores the context and plays
  the arm with the best average reward so far (epsilon-greedy).
- `SyntheticContextualEnv` — synthetic environment with a true weight
  vector per arm; `reward = theta_k . x + Gaussian noise`.
- `run_bandit()` — runs an agent for N rounds, returning
  `(total_reward, total_regret)` against the per-round oracle arm.

## Run

```bash
python contextual_bandit/demo.py
```

## Demo output

3 arms, 4-dimensional contexts, 1000 rounds, both agents in identical
environments (same seed):

```text
Arms: 3, context dim: 4, rounds: 1000
LinUCB:            total reward  1205.28, total regret   13.91 (avg 0.0139/round)
  LinUCB arm pulls: [np.int64(280), np.int64(366), np.int64(354)]
Epsilon-greedy:    total reward    23.99, total regret 1195.20 (avg 1.1952/round)
  Epsilon-greedy arm pulls: [np.int64(31), np.int64(53), np.int64(916)]
LinUCB earns 1181.29 more reward and cuts regret by 98.8% — using the context beats ignoring it.
```

The context-blind baseline gets stuck on one arm (916 of 1000 pulls)
because average reward is near zero for every arm when contexts are
zero-mean — only LinUCB, which conditions on the context, finds the
right arm each round.

## Tests

```bash
python -m pytest tests/test_contextual_bandit.py -v
```
