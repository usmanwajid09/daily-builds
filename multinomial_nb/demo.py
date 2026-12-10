"""Multinomial NB on synthetic word-count documents."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multinomial_nb.multinomial_nb import MultinomialNB

def main():
    rng = np.random.default_rng(42)
    # Two topics over a 20-word vocabulary with different word mixes.
    p_sport = np.full(20, 0.01); p_sport[:5] = 0.17
    p_tech = np.full(20, 0.01); p_tech[10:15] = 0.17
    p_sport /= p_sport.sum(); p_tech /= p_tech.sum()
    X = np.vstack([rng.multinomial(40, p_sport, size=150),
                   rng.multinomial(40, p_tech, size=150)])
    y = np.array(["sport"] * 150 + ["tech"] * 150)
    model = MultinomialNB(alpha=1.0).fit(X, y)
    print(f"MultinomialNB accuracy: {model.score(X, y):.3f}  classes: {model.classes_.tolist()}")
    print("class counts:", model.class_count_.tolist(),
          "feature_log_prob shape:", model.feature_log_prob_.shape)
    print("First 3 predictions:", model.predict(X[:3]).tolist(),
          "proba:", np.round(model.predict_proba(X[:3]), 3).tolist())

if __name__ == "__main__":
    main()
