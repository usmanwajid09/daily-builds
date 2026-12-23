# morse_code_codec

International Morse codec from scratch: A-Z, 0-9 and common
punctuation, case-insensitive, letters space-separated and words
separated by `/`. Prosigns (`<SOS>`, `<AR>`, `<SK>`, `<BT>`, `<KN>`,
`<CT>`) encode as single run-together signals. Timing helpers
produce on/off keying runs (dit 1, dah 3, gaps 1/3/7 units) with
PARIS word-speed conversion (`unit_ms = 1200 / WPM`).

## Usage

```python
from morse_code_codec.morse_code_codec import (
    encode, decode, signal_durations, total_duration_ms, unit_ms)

encode("HELLO WORLD")   # '.... . .-.. .-.. --- / .-- --- .-. .-.. -..'
decode("... --- ...")   # 'SOS'
encode("<SOS>")         # '...---...'
unit_ms(20)             # 60.0
signal_durations("E", wpm=20)      # [(True, 60.0)]
total_duration_ms("PARIS", 20)     # 2580.0 (43 units; +7 word gap = 50)
```

Unknown characters/codes, bad prosigns and non-positive WPM raise
`ValueError`. Standard library only.

## Demo

```bash
python morse_code_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_morse_code_codec.py -q
```
