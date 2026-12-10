# Multinomial Naive Bayes

Naive Bayes for non-negative count features (e.g. word counts), with
additive smoothing `alpha`, learned/uniform/explicit class priors, and
log-space prediction.

- API: `fit`, `predict`, `predict_proba`, `predict_log_proba`, `score`
  (accuracy); attributes `classes_`, `class_count_`, `feature_count_`,
  `feature_log_prob_`, `class_log_prior_`.
- Run: `python multinomial_nb/demo.py` · Tests: `pytest tests/test_multinomial_nb.py`
