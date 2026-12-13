# ter_score

TER — Translation Edit Rate (Snover et al., 2006) — implemented from
scratch with only the standard library. TER estimates the human
post-editing effort needed to turn a candidate translation into the
reference. **Lower is better.**

## How it works

```
TER = (insertions + deletions + substitutions + shifts) / reference words
```

- Insertions, deletions and substitutions are the word-level
  Levenshtein edit distance (dynamic programming, cost 1 each).
- A **shift** moves one contiguous block of candidate words to a new
  position at a cost of 1, however long the block is. Shifts are found
  greedily: try every block move, keep the one that most reduces the
  remaining edit distance (it must save more than its own cost), repeat
  until no move helps. This rewards candidates with the right phrases
  in the wrong order instead of punishing every moved word.
- `allow_shifts=False` gives plain normalised edit distance.
- `corpus_ter` is total edits / total reference words over all pairs
  (not the mean of sentence TERs).

0.0 is a perfect match; 1.0 means about as many edits as the reference
has words; longer-than-reference candidates can score above 1.0. An
empty candidate scores 1.0 (insert every reference word); an empty
reference raises `ValueError`. Tokens are lower-cased, split on
whitespace.

## Usage

```python
from ter_score.ter_score import sentence_ter, corpus_ter

sentence_ter("the cat sat on the mat", "the cat sat on the mat")  # 0.0
sentence_ter("the cat sat on the rug", "the cat sat on the mat")  # 0.1667
sentence_ter("on the mat the cat sat", "the cat sat on the mat")  # 0.1667 (one shift)
sentence_ter("on the mat the cat sat", "the cat sat on the mat",
             allow_shifts=False)                                  # 1.0
corpus_ter(["the cat sat"], ["the cat sat"])                      # 0.0
```

## Demo

```bash
python ter_score/demo.py
```

Example output:

```
Reference: 'the cat sat on the mat'
identical                        'the cat sat on the mat'
  TER: 0.0000   (without shifts: 0.0000)
one substitution                 'the cat sat on the rug'
  TER: 0.1667   (without shifts: 0.1667)
phrases swapped (one shift)      'on the mat the cat sat'
  TER: 0.1667   (without shifts: 1.0000)
disjoint                         'dogs bark loudly at night now'
  TER: 1.0000   (without shifts: 1.0000)
Corpus TER (one perfect + one substitution): 0.1111
```

## Tests

```bash
python -m pytest tests/test_ter_score.py -v
```
