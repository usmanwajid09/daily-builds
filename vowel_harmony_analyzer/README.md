# vowel_harmony_analyzer

Checks words and text for front/back vowel harmony of the kind found
in Finnish and Turkish, using only the standard library.

## How it works

Vowels are classified by **backness** (front: `e i y ä ö ü`;
back: `a o u ı`), **rounding** (`o u y ö ü` are rounded) and
**height** (low/mid/high). Following Finnish, `e` and `i` are
**neutral**: they may appear alongside either group. A word is
harmonious when its non-neutral vowels are all front or all back --
so `talossa` (a, o, a) and `kylässä` (y, ä, ä) pass, while a word
mixing e.g. `a` and `ä` does not. Accented letters fold to their
base (`é` -> `e`); `ä/ö/ü/ı` keep their own identity.

## Usage

```python
from vowel_harmony_analyzer.vowel_harmony_analyzer import (
    classify_vowel, check_harmony, harmony_score, analyze_text)

classify_vowel("ö")        # {'vowel': 'ö', 'backness': 'front',
                           #  'rounded': True, 'height': 'mid', ...}
check_harmony("talossa")   # harmonious, dominant 'back'
check_harmony("kylässä")   # harmonious, dominant 'front'
harmony_score("talossa kylässä computer")  # fraction harmonious
analyze_text("...")        # counts, disharmonious words, per-word checks
```

Empty/non-letter words, unknown vowel letters, and word-less text
raise `ValueError`.

## Demo

```bash
python -m vowel_harmony_analyzer.demo
```

Example output:

```
talossa    vowels=aoa    dominant=back     harmonious
kylässä    vowels=yää    dominant=front    harmonious
kirja      vowels=ia     dominant=back     harmonious
yö         vowels=yö     dominant=front    harmonious
evler      vowels=ee     dominant=neutral  harmonious
okul       vowels=ou     dominant=back     harmonious
computer   vowels=oue    dominant=back     harmonious
harmony    vowels=aoy    dominant=mixed    MIXED
banana     vowels=aaa    dominant=back     harmonious
synthesis  vowels=yei    dominant=front    harmonious
olympiad   vowels=oyia   dominant=mixed    MIXED

Harmony score over 11 words: 0.82 (disharmonious: harmony, olympiad)
```

## Limitations

Spelling-based heuristic, not pronunciation: English `y` is treated
as the Finnish front vowel /y/, silent letters count, and loanword
exceptions and compound boundaries (where harmony resets) are not
modelled. Rounding harmony (Turkish) is reported via
`rounded_vowels()` but not enforced in the harmony verdict.

## Tests

```bash
python -m pytest tests/test_vowel_harmony_analyzer.py -q
```
