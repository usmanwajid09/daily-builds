# textrank_summarizer

TextRank extractive summarization (Mihalcea & Tarau, 2004).
Sentences become nodes in a graph; edges are weighted by the cosine
similarity of the sentences' TF-IDF vectors. PageRank is run on that
graph (damping 0.85), and the top-k sentences — returned in their
original order — form the summary. Only numpy and the standard
library are used.

## Usage

```python
from textrank_summarizer.model import SAMPLE_TEXT, summarize

print(summarize(SAMPLE_TEXT, num_sentences=3))
# ['A machine learning model is trained on examples ...',
#  'Training data is the foundation of every machine learning ...',
#  'Overfitting happens when a model memorises its training data ...']
```

`summarize()` raises `ValueError` for empty text or
`num_sentences < 1`; asking for more sentences than the text has
returns the whole text. `TextRankSummarizer(text).ranked_sentences()`
returns every (sentence, PageRank score) pair, best first.

## Demo

```bash
python textrank_summarizer/demo.py
```

Example output:

```
sentences: 10
PageRank scores (best first):
  0.1649  Overfitting happens when a model memorises its training data instead of ...
  0.1406  Training data is the foundation of every machine learning system, becaus...
  0.1317  A machine learning model is trained on examples and then makes predictio...
  0.1284  To detect overfitting, data scientists split their data into training an...
  0.0964  Machine learning is a field of artificial intelligence where computers l...
  0.0894  Once a model performs well on test data, it can be deployed so that real...
  0.0674  Machine learning already powers search engines, recommendations, and voi...
  0.0674  Good machine learning practice also means cleaning the data, handling mi...
  0.0618  Supervised learning uses labelled examples, so the model learns to map i...
  0.0521  Unsupervised learning looks for hidden structure in data without any lab...
summary (top 3, original order):
  - A machine learning model is trained on examples and then makes predictions on new data it has never seen before.
  - Training data is the foundation of every machine learning system, because a model can only learn what its training data shows it.
  - Overfitting happens when a model memorises its training data instead of learning general patterns, and then performs poorly on new data.
```

## Tests

```bash
python -m pytest tests/test_textrank_summarizer.py -q
```

14 tests: sentence splitting, summary length and original order,
top-ranked sentence selection, PageRank scores summing to 1,
over-requesting sentences, the module-level helper, and input
validation.
