# Passive-Aggressive Regressor

Passive-Aggressive regressor (PA-I / PA-II) with epsilon-insensitive loss,
implemented from scratch with numpy only.

An online learner: after each sample the weights stay put when the
prediction is within `epsilon` of the target (passive) and otherwise move
just enough to fix that sample (aggressive). PA-I
(`loss="epsilon_insensitive"`) caps the step at `C`; PA-II
(`loss="squared_epsilon_insensitive"`) shrinks it smoothly with `C`.
Supports repeated passes over the data (`fit`), single-pass updates on new
data (`partial_fit`), and an optional intercept.

## How to run

```bash
python passive_aggressive_regressor/demo.py
```

## Example output

```
Passive-Aggressive regressor (epsilon=0.1, C=1.0)
Train samples: 240, test samples: 60
PA-I  test R^2: 0.976 (passes: 1000)
PA-II test R^2: 0.983 (passes: 1000)
PA-I learned coefficients: [2.888, -1.744] intercept: 1.21
True coefficients: [3.0, -2.0], intercept: 1.0
PA-I test R^2 after 10 more online samples: 0.973
```

## Usage

```python
from passive_aggressive_regressor.model import PassiveAggressiveRegressor

model = PassiveAggressiveRegressor(C=1.0, epsilon=0.1).fit(X_train, y_train)
print(model.predict(X_test))
print(model.score(X_test, y_test))
model.partial_fit(X_new, y_new)  # keep learning online
```

## Tests

```bash
pytest tests/test_passive_aggressive_regressor.py
```
