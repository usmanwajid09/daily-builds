# keyword_extractor_rake

RAKE keyword extraction from scratch: stopword/punctuation splitting into
candidate phrases, word degree/frequency scores `(degree + freq) / freq`,
and phrase scores summed from word scores.

## Usage

```python
from keyword_extractor_rake.rake import RakeKeywordExtractor, extract_keywords

print(extract_keywords("Linear algebra and linear systems. Systems of equations.", top_k=3))
extractor = RakeKeywordExtractor(min_phrase_words=2, max_phrase_words=3)
print(extractor.extract("machine learning models learn from data", top_k=2))
```

Empty/non-string text, bad phrase-length bounds, and `top_k < 1` raise
`TypeError`/`ValueError`. Text containing only stopwords returns `[]`.

## Demo

```bash
python keyword_extractor_rake/demo.py
```

## Tests

```bash
python -m pytest tests/test_keyword_extractor_rake.py -q
```
