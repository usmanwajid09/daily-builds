# Gaussian Naive Bayes, from scratch

Models each class as a product of independent per-feature Gaussians
(mean `theta_`, variance `var_`, both estimated from the training data)
and classifies by Bayes' rule: predict the class maximising
`log P(class) + sum_j log N(x_j; theta_cj, var_cj)`. "Naive" is the
feature-independence assumption — wrong in general, yet the classifier
is fast, needs little data, and often works well anyway.

A variance-smoothing floor (`var_smoothing` × the largest feature
variance in the training set, the scikit-learn convention) is added to
every variance so a feature that is constant within a class cannot
cause a division by zero. Custom class `priors` may be supplied;
otherwise class frequencies are used. `predict_log_proba` normalises
the joint log-likelihood with the log-sum-exp trick.

## Usage

```python
from gaussian_nb_classifier import GaussianNB

clf = GaussianNB(var_smoothing=1e-9).fit(X_train, y_train)
clf.predict(X_test)
clf.predict_proba(X_test)       # rows sum to 1
clf.predict_log_proba(X_test)
clf.score(X_test, y_test)
```

## Run

```bash
python -m gaussian_nb_classifier.demo
python -m pytest tests/test_gaussian_nb_classifier.py -q
```

The demo fits three Gaussian blobs (where the model assumptions hold
exactly) and prints priors, recovered means, and train/test accuracy.
