# morpheme_segmenter

Rule-based English morpheme segmentation (prefix + root + suffixes)
using only the standard library.

## How it works

- **Prefixes** (`un-`, `re-`, `pre-`, `dis-`, `inter-`, ...) and
  **suffixes** (`-ing`, `-ed`, `-ness`, `-tion`, `-able`, ...) are
  matched longest-first; suffixes strip repeatedly, so
  `teachers -> teach + er + s`.
- **Spelling repairs**: consonant undoubling (`running -> run + ing`,
  `stopped -> stop + ed`), `i -> y` restoration
  (`studies -> study + es`, `unhappiness -> un + happy + ness`), and
  silent-`e` restoration for a small known-stem list
  (`making -> make + ing`).
- **Guards**: the root must keep at least 3 letters (2 after a
  prefix, so `redo -> re + do`), `-s` is not stripped from
  `class`/`bus`/`this`, and `-es` only after sibilants (`boxes`).

## Usage

```python
from morpheme_segmenter.morpheme_segmenter import (
    segment_word, analyze_word, segment_text, morpheme_stats)

segment_word("unhappy")    # ['un', 'happy']
segment_word("running")    # ['run', 'ing']
analyze_word("teachers")   # {'prefix': None, 'root': 'teach',
                           #  'suffixes': ['er', 's'], ...}
morpheme_stats("the unhappy teachers were running")
```

Empty/non-letter words and word-less text raise `ValueError`.

## Demo

```bash
python -m morpheme_segmenter.demo
```

Example output:

```
unhappy      -> un + happy
running      -> run + ing
stopped      -> stop + ed
making       -> make + ing
studies      -> study + es
teachers     -> teach + er + s
unhappiness  -> un + happy + ness
preview      -> pre + view
boxes        -> box + es
king         -> king

Text: 10 words, 18 morphemes (1.80/word), common suffixes [('ing', 2), ('es', 2), ('er', 1), ('s', 1)], common prefixes [('un', 1), ('pre', 1)]
```

## Limitations

Heuristic, no dictionary: roots are not validated, so words whose
"affix" belongs to the root can be over-segmented
(`understand -> under + stand`, `preview` above is genuinely
`pre + view` but `prevent` would also split). Silent-`e` restoration
only covers a small stem list, and irregular forms (`went`, `mice`)
are returned whole.

## Tests

```bash
python -m pytest tests/test_morpheme_segmenter.py -q
```
