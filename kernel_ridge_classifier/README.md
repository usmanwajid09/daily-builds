# kernel_ridge_classifier

One-vs-rest kernel ridge classification: regress onto +1/-1 class targets
in kernel space with a single linear solve `(K + alpha*I)^-1 Y`, then
predict the class with the highest score. Supports RBF (default) and
linear kernels; `alpha` is the ridge strength and `gamma` the RBF bandwidth
(default `1 / n_features`).

## Run

```bash
python kernel_ridge_classifier/demo.py
python -m pytest tests/test_kernel_ridge_classifier.py -q
```

## Example output

```
rbf    kernel: train acc=1.000 test acc=1.000
linear kernel: train acc=0.570 test acc=0.527
scores for first 3 test points:
 [[ 1.    -1.   ]
  [ 0.995 -0.995]
  [ 1.029 -1.029]]
predicted: [0 0 0] true: [0 0 0]
```

The RBF kernel separates the concentric rings perfectly, while a linear
kernel cannot do better than chance on this geometry.
