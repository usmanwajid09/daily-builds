# pos_tagger_brill

A Brill transformation-based part-of-speech tagger (Brill, 1992)
implemented from scratch in pure Python (standard library only).
Everything is learned from the tagged sentences you supply -- no
external tagger, lexicon or NLTK is involved.

## How it works

1. **Baseline** -- tag every word with its most frequent tag in the
   training corpus (unseen words get the overall most frequent tag).
2. **Transformations** -- learn an ordered list of rules of the form
   "change tag A to tag B when the context looks like X", where X is
   the previous word, the next word, the previous tag, the next tag,
   or the word's last 2 or 3 letters. Rules are learned greedily: at
   each step the rule with the largest net gain (errors fixed minus
   errors introduced) over the whole training corpus is kept, then
   applied, and learning repeats until no rule beats the minimum gain.
   Ties are broken deterministically, so training is reproducible.

## Usage

```python
from pos_tagger_brill import BrillTagger

train = [
    [("The", "DT"), ("cat", "NN"), ("sat", "VBD")],
    [("I", "PRP"), ("saw", "VBD"), ("the", "DT"), ("saw", "NN")],
    # ... more tagged sentences
]
tagger = BrillTagger()
tagger.train(train, max_rules=50, min_gain=1)
tagger.tag(["I", "saw", "the", "saw"])
# [("I", "PRP"), ("saw", "VBD"), ("the", "DT"), ("saw", "NN")]
```

`tagger.rules` holds the learned rules as
`(from_tag, to_tag, template, value)` tuples, in the order they are
applied. Tagging before training raises `RuntimeError`; empty or
malformed training data raises `ValueError`.

## How to run

```bash
python pos_tagger_brill/demo.py
python -m pytest tests/test_pos_tagger_brill.py
```

## Example output

```
Brill tagger demo
=================

Training accuracy: 36/36 = 100%
Learned 2 transformation rules:
  VBD -> NN  when prev_tag == 'DT'
  VBD -> NN  when prev_word == 'bird'

  The dog saw the bird
  -> [('The', 'DT'), ('dog', 'NN'), ('saw', 'VBD'), ('the', 'DT'), ('bird', 'NN')]

  I saw the saw
  -> [('I', 'PRP'), ('saw', 'VBD'), ('the', 'DT'), ('saw', 'NN')]

  She runs fast
  -> [('She', 'PRP'), ('runs', 'VBZ'), ('fast', 'RB')]
```
