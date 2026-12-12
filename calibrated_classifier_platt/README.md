# Calibrated Classifier (Platt Scaling)

Internal hinge-loss linear scorer whose margins are mapped to honest probabilities by a Platt sigmoid `sigmoid(a*s + b)` fitted on a held-out calibration split; reports Brier score and log loss before/after.

- Run: `python calibrated_classifier_platt/demo.py` · Tests: `pytest tests/test_calibrated_classifier_platt.py`
