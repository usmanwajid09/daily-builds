# Complement Naive Bayes

Text classification with **Complement Naive Bayes** (Rennie et al.,
2003), implemented by hand with numpy — no sklearn:

- **Idea**: for each class `c`, estimate the word distribution of the
  *complement* of `c` — all training documents **not** in class `c` —
  instead of the distribution of `c` itself. This works better than
  plain multinomial NB on imbalanced text, where frequent classes
  otherwise dominate.
- **Estimates**: `theta_ci = (N_ci + alpha) / (sum_j N_cj + alpha * V)`
  where `N_ci` counts word `i` outside class `c`, `alpha` is Laplace
  smoothing (default 1.0) and `V` is the vocabulary size. The weight
  is `w_ci = log(theta_ci)`, kept on the log-probability scale.
- **Prediction**: a document scores `sum_i x_i * w_ci` per class and
  takes the class with the **lowest** score (its words look least like
  that class's complement); a log-prior term is subtracted from the
  score when `fit_prior=True`. `predict_proba` is a softmax over the
  negated scores, so each row sums to 1.
- **Input**: text documents (strings or token lists) or a multinomial
  count matrix — for a count matrix a `vocabulary` must be supplied.
  Words never seen in training are ignored at prediction time; a
  document of only unseen words falls back to the class priors.

## Corpus

A built-in synthetic 3-class corpus (`sports` / `technology` /
`cooking`): each class owns 20 keywords, each document mixes 6–10 of
its class's words with 2–3 shared filler words. 90 training docs and
30 test docs, seeded for reproducibility.

## How to run

```bash
python complement_nb/demo.py
```

The demo trains on the synthetic corpus, prints train/test accuracy
and a few example predictions with probabilities (including a
document made only of unseen words).

## Example output

```
Complement Naive Bayes (alpha=1.0) on synthetic text corpus
Classes: [np.str_('cooking'), np.str_('sports'), np.str_('technology')]
Vocabulary size: 76 words
Train docs: 90, test docs: 30
Train accuracy: 1.000 (90/90)
Test accuracy:  1.000 (30/30)

Example predictions:
  "goal striker penalty victory fans cheered in the stadium"
    -> sports {'cooking': 0.0, 'sports': 1.0, 'technology': 0.0} (true: sports)
  "the server database algorithm runs the python code"
    -> technology {'cooking': 0.0, 'sports': 0.0, 'technology': 1.0} (true: technology)
  "chef baked bread with spices in the kitchen oven"
    -> cooking {'cooking': 1.0, 'sports': 0.0, 'technology': 0.0} (true: cooking)
  "zebra quantum blorp flibberty"
    -> cooking {'cooking': 0.333, 'sports': 0.333, 'technology': 0.333} (true: unseen words)
```

## Tests

```bash
python -m pytest tests/test_complement_nb.py
```

18 tests, all passing.
