# wordpiece_tokenizer

BERT-style WordPiece: training starts from single characters
(continuations prefixed with `##`) and repeatedly merges the pair
with the highest likelihood score `freq(pair) / (freq(a) *
freq(b))`, which glues morpheme-like units together before merely
frequent ones. Encoding is greedy longest-match-first per word;
a word that cannot be fully covered becomes `[UNK]`, as does a
word longer than `max_word_chars`. Special tokens `[PAD]`, `[UNK]`,
`[CLS]`, `[SEP]`, `[MASK]` head the vocabulary. Standard library
only.

## Usage

```python
from wordpiece_tokenizer.wordpiece_tokenizer import WordPieceTokenizer

tokenizer = WordPieceTokenizer.train(corpus, vocab_size=120)
tokens = tokenizer.tokenize("the cats are running")  # ## continuations
ids = tokenizer.encode("the cats are running")
assert tokenizer.decode(ids) == "the cats are running"
```

Empty corpora, a `vocab_size` too small for the special and
character tokens, unknown ids, and orphan `##` continuations raise
`ValueError`; wrong input types raise `TypeError`.

## Demo

```bash
python wordpiece_tokenizer/demo.py
```

## Tests

```bash
python -m pytest tests/test_wordpiece_tokenizer.py -q
```
