# XGBoost From Scratch

Simplified **gradient-boosted regression trees** in the style of
XGBoost, implemented by hand with numpy only — no sklearn, scipy or
matplotlib.

## What it does

`XGBoostRegressor` fits an additive ensemble of regression trees to a
squared-error loss, one tree at a time, each new tree correcting the
residuals of the ensemble so far. A `DecisionStumpRegressor` (a single
depth-1 tree) is included as the baseline the booster has to beat.

## How it works

- **Histogram-ish binned splits**: each feature is cut into 32
  quantile bins; gradients and hessians are histogrammed per bin and
  the best split is found from the cumulative histograms, instead of
  scanning every data point.
- **XGBoost gain**: a split is scored with
  `0.5 * (G_L^2/(H_L+λ) + G_R^2/(H_R+λ) − G^2/(H+λ)) − γ`, and leaf
  weights are `−G/(H+λ)`, so the L2 leaf regularisation `λ`
  (`reg_lambda`) shrinks leaf weights towards zero.
- **Learning rate**: each tree's contribution is scaled by
  `learning_rate` before being added to the ensemble.
- **Early stopping**: when `early_stopping_rounds` is set, a
  validation split is held out; boosting stops once its MSE has not
  improved for that many rounds, and only the trees up to the best
  round are kept.
- **Validation**: bad shapes, empty or non-finite data, unfitted
  `predict()`, and invalid hyperparameters all raise `ValueError`
  with a clear message.

## How to run

```bash
python xgboost_from_scratch/demo.py
```

The demo fits the booster (max 300 rounds, learning rate 0.15,
depth 3, λ=1.0, early stopping after 10 non-improving rounds) on
synthetic data with a non-linear target
`y = 10*sin(x0) + x1^2 + 3*x2*x3 − 2*x4 + noise`, and compares it
against a single decision stump.

## Example output

```
Gradient-boosted trees (XGBoost-style, from scratch)
-----------------------------------------------------
Training rows: 800   Test rows: 200   Features: 5
Max boosting rounds: 300   Trees actually used: 205 (early stopping, best round 204)
Best validation MSE: 2.8668

Train R^2: 0.9845
Test  R^2: 0.9552
Stump baseline test R^2: 0.5881

Boosted trees beat the single stump by 0.3670 R^2 points.
```

## Tests

```bash
python -m pytest tests/test_xgboost_from_scratch.py
```

13 tests, all passing. They cover fit/predict shapes, test R²
beating the stump baseline, early stopping using fewer trees than
the max, λ shrinking leaf weights, input-validation errors,
unfitted-predict errors, reproducibility with a fixed seed, and
training MSE decreasing as trees are added.
