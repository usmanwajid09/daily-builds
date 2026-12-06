# Logistic regression with Newton's method (IRLS), from scratch

A tiny binary logistic regression classifier — no scikit-learn, just
numpy. It trains with Newton's method, also known as iteratively
reweighted least squares (IRLS): each iteration computes the gradient
and Hessian of the regularised log-loss and solves the Newton system
`H @ step = gradient` for the full step. An L2 penalty on the weights
(`C` is the inverse strength, as in scikit-learn) keeps the problem
well-posed; the intercept is never penalised.

## Why Newton's method?

Gradient descent needs a learning rate and hundreds or thousands of
small steps. Newton's method uses the curvature (the Hessian) to take
the right-sized step, so it converges quadratically — typically in
under 10 iterations on a well-separated problem, with no learning rate
to tune. The trade-off is cost per iteration: building and solving the
`(n_features + 1) x (n_features + 1)` system, which is cheap for the
small feature counts this is aimed at. This differs from the sibling
`logistic_regression` folder, which trains the same model by batch
gradient descent.

## Usage

```bash
pip install -r requirements.txt
python -m logistic_regression_newton.demo
```

This generates two Gaussian blobs, fits on 80% of the data, and prints
test accuracy, the number of Newton iterations, and the learned weights.

```python
from logistic_regression_newton.logistic import LogisticRegressionNewton

model = LogisticRegressionNewton(C=1.0).fit(X_train, y_train)
model.predict(X_test)        # class labels (any two distinct labels work)
model.predict_proba(X_test)  # shape (n, 2), rows sum to 1
model.score(X_test, y_test)  # accuracy
model.n_iter_                # Newton iterations run
model.converged_             # True when the step fell below tol
```

## Example output

```
Train size: 160, test size: 40
Newton iterations to converge: 9 (converged: True)
Test accuracy: 1.000
Weights: [1.627, 1.399], intercept: -0.219
First 5 predictions: [1, 1, 0, 0, 0]
First 5 true labels: [1, 1, 0, 0, 0]
```

## Run tests

```bash
python -m pytest tests/test_logistic_regression_newton.py -v
```
