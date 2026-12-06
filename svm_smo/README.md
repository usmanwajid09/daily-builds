# SVM trained with the SMO algorithm

A binary support-vector classifier — no scikit-learn, just numpy. It
solves the dual SVM problem with Platt's sequential minimal optimization
(SMO): at each step it picks a pair of Lagrange multipliers and solves
their 2-variable sub-problem analytically, clipping the update to the
`[L, H]` box bounds, updating the intercept from `b1`/`b2`, and keeping
an error cache to pick the second multiplier (the one maximising
`|E_i - E_j|`). Supports linear and RBF kernels.

## How it differs from `svm_from_scratch`

`svm_from_scratch` trains a *linear-only* SVM by stochastic gradient
descent on the *primal* objective (hinge loss + regularisation), stepping
through one sample at a time with a fixed learning rate. This module
instead solves the *dual* problem by coordinate ascent: each SMO step is
an exact, closed-form update of two multipliers, so there is no learning
rate to tune and no gradient noise. Because it works in the dual, it can
use kernels — the RBF kernel separates data (like concentric circles)
that no straight line can.

## Usage

```bash
pip install -r requirements.txt
python -m svm_smo.demo
```

The demo fits a linear-kernel SVM on two Gaussian blobs and an
RBF-kernel SVM on concentric circles, then prints train/test accuracy
and the number of support vectors for each.

## Example output

```
Blobs (linear kernel):
  Train accuracy: 0.994
  Test accuracy:  1.000
  Support vectors: 6
Circles (RBF kernel):
  Train accuracy: 1.000
  Test accuracy:  1.000
  Support vectors: 19
```

## Run tests

```bash
python -m pytest tests/test_svm_smo.py -v
```
