# Focal Loss Classifier

Logistic regression trained with **focal loss**
`−α_t (1−p_t)^γ log p_t`, which down-weights easy examples so hard and
minority-class examples drive training. `gamma=0` recovers weighted
cross-entropy. Full-batch gradient descent, standardised features,
one-vs-rest for multiclass.

- API: `fit`, `predict`, `predict_proba`, `score`, plus standalone
  `focal_loss(y, p, gamma, alpha)`.
- Run: `python focal_loss_classifier/demo.py` · Tests: `pytest tests/test_focal_loss_classifier.py`
