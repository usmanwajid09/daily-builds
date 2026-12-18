# pangram_checker

Pangram / perfect-pangram / lipogram checking and the shortest
pangram window in a text. Standard library only.

## How it works

Only ASCII a–z count. A pangram uses all 26 letters at least once; a
perfect pangram uses each exactly once. A lipogram avoids chosen
letter(s) entirely. `shortest_pangram_window` slides a window over
letter positions and returns the shortest slice of the *original*
text (interior spaces/punctuation kept) covering all 26 letters, or
`None` if the text is not a pangram.

## Usage

```python
from pangram_checker.pangram_checker import (
    is_pangram, is_perfect_pangram, missing_letters, is_lipogram)

is_pangram("The quick brown fox jumps over the lazy dog")  # True
is_perfect_pangram("Mr. Jock, TV quiz PhD, bags few lynx")  # True
missing_letters("Hello world")  # 'abcfgijkmnpqstuvxyz'
is_lipogram("A cat sat on a mat", "e")  # True
```

Empty text and non-letter forbidden sets raise `ValueError`.

## Demo

```bash
python pangram_checker/demo.py
```

## Limitations

Accented letters are ignored rather than folded to ASCII, so a text
relying on `é` for its `e` is (correctly, by these rules) not a pangram.

## Tests

```bash
python -m pytest tests/test_pangram_checker.py -q
```
