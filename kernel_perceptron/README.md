# Kernel Perceptron

Dual-form perceptron: updates a dual coefficient only on mistakes, so
the decision function is a kernel expansion over support points.
Linear, RBF and polynomial kernels; multiclass one-vs-rest.

- API: `fit`, `predict`, `decision_function`, `score`; attributes
  `dual_coef_`, `support_`, `mistakes_history_`.
- Run: `python kernel_perceptron/demo.py` · Tests: `pytest tests/test_kernel_perceptron.py`
