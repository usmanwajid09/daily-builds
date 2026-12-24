# pocket_perceptron

Gallant's **pocket algorithm** (1990): a perceptron that keeps the
best-so-far weights "in the pocket" instead of wherever the last
update landed. On linearly separable data it converges like a plain
perceptron (and stops early); on overlapping, non-separable data —
where the plain perceptron bounces forever — the pocket weights are
guaranteed never worse than any weights visited during training,
including the final ones. numpy only, deterministic by default.

## Usage

```python
import numpy as np
from pocket_perceptron.pocket_perceptron import PocketPerceptron

X = np.array([[2, 2], [3, 1], [-2, -1], [-3, -2]], dtype=float)
y = np.array([1, 1, 0, 0])            # any two labels work, even strings

model = PocketPerceptron(learning_rate=1.0, max_epochs=1000).fit(X, y)
model.predict([[5, 5], [-5, -5]])     # array([1, 0])
model.score(X, y)                     # 1.0
model.pocket_score_                   # best training accuracy seen
model.coef_, model.intercept_         # pocket weights
model.final_coef_                     # where the plain perceptron ended
model.history_                        # pocket score after each epoch
```

`shuffle=True` (seeded by `random_state`) randomises sample order per
epoch. Non-binary labels, shape mismatches, NaN/inf features, bad
hyperparameters, and predicting before `fit` all raise `ValueError`.

## Demo

```bash
python pocket_perceptron/demo.py
```

## Tests

```bash
python -m pytest tests/test_pocket_perceptron.py -q
```
