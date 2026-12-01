# word_frequency_analyzer

Word frequency analysis for a text: tokenises to lower-case words,
optionally removes stopwords, counts frequencies, ranks words, lists
the hapax legomena (words seen exactly once), and checks Zipf's law
with a log-log linear regression of log(frequency) on log(rank) —
Zipf's law predicts a slope near -1.

## Usage

```python
from word_frequency_analyzer.model import SAMPLE_TEXT, WordFrequencyAnalyzer

analyzer = WordFrequencyAnalyzer(SAMPLE_TEXT)
print(analyzer.most_common(3))   # [('python', 9), ('data', 7), ('learning', 4)]
print(analyzer.hapax_count())    # 21
print(analyzer.zipf_fit())
# {'slope': -0.68, 'intercept': 2.15, 'correlation': -0.956, 'r_squared': 0.915}
```

`WordFrequencyAnalyzer(text, remove_stopwords=True)` raises
`ValueError` for empty text or text with no tokens left after
stopword removal; `zipf_fit()` needs at least 3 distinct words.

## Demo

```bash
python word_frequency_analyzer/demo.py
```

Example output:

```
total tokens (stopwords removed): 62
unique tokens: 33
top 10 words:
   1. python       9
   2. data         7
   3. learning     4
   4. science      3
   5. machine      3
   6. code         3
   7. use          2
   8. analysis     2
   9. faster       2
  10. easy         2
hapax legomena (words seen once): 21
  examples: because, building, day, developers, door, every, helps, language
Zipf fit (log frequency vs log rank):
  slope -0.680 (Zipf's law predicts about -1)
  correlation -0.956, R-squared 0.915
```

## Tests

```bash
python -m pytest tests/test_word_frequency_analyzer.py -q
```

12 tests: tokenisation and stopword removal, counts and ranks,
hapax legomena, the Zipf fit on the sample text, and input validation.
