# text_entropy_analyzer

Shannon entropy of text, using only the standard library: character
and word entropy, perplexity (effective alphabet/vocabulary size),
redundancy versus the maximum possible entropy, and side-by-side
comparison of several texts.

## How it works

- **Entropy** `H = -sum(p * log2(p))` over the character (or word)
  distribution, in bits per symbol by default (`base=` changes units).
- **Max entropy** is `log2(k)` for `k` distinct symbols (uniform use).
- **Perplexity** is `2 ** H`: how many equally-likely symbols the text
  behaves like.
- **Redundancy** is `1 - H / H_max` in `[0, 1]`; a single repeated
  symbol scores 1.0. Higher redundancy = more predictable/compressible.
- Words are lower-cased `[a-z0-9']+` tokens; characters are counted
  as-is (pass `ignore_case=True` to fold case).

## Usage

```python
from text_entropy_analyzer.text_entropy_analyzer import (
    char_entropy, word_entropy, redundancy, analyze_text, compare_texts)

char_entropy("aaaa")            # 0.0
char_entropy("abcd")            # 2.0 (uniform over 4 symbols)
word_entropy("a b a b")         # 1.0
redundancy("the the the")       # high: one word dominates
analyze_text("the cat sat")     # dict of char/word stats
compare_texts({"a": "...", "b": "..."})  # profiles, highest char H first
```

Empty text, text with no words (for word-level functions), a bad
`base`, or a bad `level` raise `ValueError` with a clear message.

## Demo

```bash
python -m text_entropy_analyzer.demo
```

Example output:

```
varied       char H=4.335 bits (max 4.585, perplexity 20.2, redundancy 0.05)  word H=3.000 bits (8/8 distinct words)
english      char H=4.225 bits (max 4.755, perplexity 18.7, redundancy 0.11)  word H=3.922 bits (17/20 distinct words)
repetitive   char H=1.998 bits (max 2.000, perplexity 4.0, redundancy 0.00)  word H=0.000 bits (1/8 distinct words)
```

## Limitations

Unigram entropy only: it ignores symbol order, so an anagram scores
identically and real compressibility (which exploits context) is
underestimated. Short texts give noisy estimates.

## Tests

```bash
python -m pytest tests/test_text_entropy_analyzer.py -q
```
