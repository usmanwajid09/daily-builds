# lexical_diversity_analyzer

Measures how varied a text's vocabulary is, with both the classic
type-token ratio and length-robust alternatives from corpus linguistics.

## How it works

- **TTR** — types / tokens. Simple, but shrinks as text grows.
- **MTLD** — mean length of sequential word strings that keep TTR ≥ 0.72,
  averaged over forward and backward passes. Higher = more diverse.
- **vocd-D** — mean TTR of randomly sampled windows of several sizes is
  fitted to the theoretical curve `TTR(N) = (D/N)(sqrt(1 + 2N/D) − 1)`;
  D is found by grid search. Sampling is seeded, so results are
  deterministic. Higher = more diverse.
- **Yule's K** — `10^4 (S2 − S1) / S1²`, S1 = tokens, S2 = sum of squared
  type frequencies. Higher = *less* diverse (more repetition).
- **Herdan's C** — `log(types) / log(tokens)`, in [0, 1].

## Usage

```python
from lexical_diversity_analyzer.lexical_diversity_analyzer import (
    analyze_lexical_diversity, mtld, type_token_ratio)

type_token_ratio("the cat sat on the mat")   # 5/6
mtld("the cat sat on the mat and slept")
analyze_lexical_diversity(long_text)  # all measures in one dict (>=10 tokens)
```

Input may be a string or a pre-tokenized list of tokens.

## Run

```bash
python lexical_diversity_analyzer/demo.py
python -m pytest tests/test_lexical_diversity_analyzer.py -q
```
