# Clickbait Headline Detector

Detects clickbait headlines from scratch, using only the Python standard
library — no numpy, sklearn, nltk or matplotlib.

## What it does

Given a headline, the detector says whether it is **clickbait** or
**not clickbait**, with a probability for each class.

## How it works

1. **Hand-crafted features** (`extract_features` in `detector.py`) — each
   headline becomes a small bag of lexical/style features:
   - superlatives (`best`, `amazing`, `incredible`, `shocking`, ...)
   - numbers / digits and listicle numbers (`7 ways...`, `10 reasons...`)
   - question words (`what`, `why`, `how`, ...) and question marks
   - second-person pronouns (`you`, `your`)
   - known clickbait phrases (`you won't believe`, `this one trick`,
     `doctors hate`, `what happens next`, ...)
   - exclamation marks, ALL-CAPS words, vague demonstratives
     (`this`, `that`, `these`), and headline length cues
2. **Multinomial Naive Bayes** with Laplace smoothing, trained on a
   built-in labelled dataset of **50 headlines (25 clickbait / 25 not
   clickbait)** with a deterministic 80/20 train/test split (seed 42):
   40 train / 10 test.

## API

```python
from clickbait_detector.detector import (
    extract_features, train, predict, predict_proba, evaluate,
)

feats = extract_features("You Won't Believe This One Trick!")
# {'has_superlative': 0, 'has_number': 0, 'is_listicle': 0, ..., 'word_count': 6}

model = train()                                  # trains on the built-in split
predict("10 Secrets Doctors Don't Want You to Know!")   # 'clickbait'
predict_proba("City Council Approves Road Repairs")     # {'clickbait': 0.01, 'not_clickbait': 0.99}
evaluate(model)                                  # {'accuracy': ..., 'precision': ..., 'recall': ..., ...}
```

Input validation: `extract_features` / `predict` raise `TypeError` for a
non-string headline and `ValueError` for an empty/whitespace-only one.

## How to run

From the repo root (`daily-builds`):

```bash
~/workspace/db-venv/bin/python -m clickbait_detector.demo
~/workspace/db-venv/bin/python -m pytest tests/test_clickbait_detector.py -v
```

`demo.py` also runs standalone from any directory.

## Example output

```
Clickbait Headline Detector (Naive Bayes, stdlib only)
============================================================
Dataset: 50 headlines (25 clickbait / 25 not clickbait)
Train: 40 headlines, Test: 10 headlines (seed 42, 80/20 split)

Held-out test metrics:
  accuracy : 1.000
  precision: 1.000
  recall   : 1.000
  confusion: TP=6 FP=0 FN=0 TN=4 (n=10)

Fresh headlines:
  [clickbait] 1.00  You Won't Believe How Cheap This House Is!
  [clickbait] 1.00  10 Things Your Teacher Never Told You About Exams
  [not_clickbait] 0.02  City Council Votes to Repair Bridge on Main Street
  [not_clickbait] 0.05  Scientists Publish New Data on Ocean Temperatures
  [clickbait] 0.99  The Shocking Secret Behind Your Favorite Snack
  [not_clickbait] 0.07  Local School Wins Regional Science Competition
```

(Exact metric values depend on the dataset; the numbers above are from the
current run — see the demo output for the live figures.)
