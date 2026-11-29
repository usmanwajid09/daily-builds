# Principal Component Regression (PCR), from scratch

Principal Component Regression — no scikit-learn, just numpy. It runs
PCA on the centred features (via SVD), keeps the first `n_components`
principal components, then fits ordinary least squares on the component
scores. The regression sees a few orthogonal directions instead of many
correlated raw features, which tames multicollinearity.

## Why

When features are strongly correlated, plain OLS coefficients become
wildly unstable — tiny data changes flip their signs — even though
predictions stay fine. PCR throws away the low-variance directions
that carry mostly noise, keeps the directions that actually vary, and
gives stable, interpretable coefficients at almost no cost in accuracy.

## Usage

```bash
pip install -r requirements.txt
python pcr_regressor/demo.py
```

```python
from pcr_regressor.model import PCRRegressor

model = PCRRegressor(n_components=1)
model.fit(X_train, y_train)
model.predict(X_test)
model.transform(X_test)  # project onto the fitted components
```

## Demo output (seed 42)

Three features with `x2 ~ x1` and `x3 ~ 2*x1`, target `y = 3*x1 + noise`:

```
Components: 1
  Explained variance ratio: [0.9974]
  Cumulative explained variance: 0.9974
  Test R^2: 0.9876
  Coefficients: [0.499, 0.5, 0.996], intercept: -0.022
Components: 2
  Explained variance ratio: [0.9974, 0.0021]
  Cumulative explained variance: 0.9996
  Test R^2: 0.9870
  Coefficients: [0.513, 0.113, 1.184], intercept: -0.020
Components: 3
  Explained variance ratio: [0.9974, 0.0021, 0.0004]
  Cumulative explained variance: 1.0000
  Test R^2: 0.9891
  Coefficients: [2.328, -0.19, 0.426], intercept: -0.024
Plain OLS (all features) test R^2: 0.9891
Plain OLS coefficients: [2.328, -0.19, 0.426] (unstable under collinearity)
First 5 PCR(1) predictions: [-2.924, -2.139, 6.4, -2.608, 2.569]
First 5 true values: [-2.52, -1.985, 6.607, -2.273, 2.618]
```

One component already explains 99.74% of the variance and matches OLS
accuracy, with stable coefficients.

## Run tests

```bash
python -m pytest tests/test_pcr_regressor.py -v
```
