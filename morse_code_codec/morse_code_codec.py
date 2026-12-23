"""Morse code codec with timing-signal generation, from scratch.

Encodes A-Z, 0-9 and common punctuation to International Morse
(letters separated by single spaces, words by ``" / "``) and decodes
back, case-insensitively.  A few prosigns (SOS, AR, SK, BT, KN) are
supported: ``<SOS>`` in text encodes as one run-together signal.
Timing helpers turn text into on/off keying durations using the
standard ratios (dit 1, dah 3, intra-character gap 1, letter gap 3,
word gap 7 units) and the PARIS word-speed convention, where one
unit lasts ``1200 / WPM`` milliseconds.
"""

from __future__ import annotations

__all__ = [
    "CHAR_TO_MORSE", "MORSE_TO_CHAR", "PROSIGNS",
    "encode", "decode", "encode_morse", "decode_morse",
    "unit_ms", "wpm_from_unit_ms",
    "timing_units", "signal_durations", "total_duration_ms",
]

CHAR_TO_MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..",
    "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..",
    "9": "----.", "0": "-----",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "'": ".----.",
    "!": "-.-.--", "/": "-..-.", "(": "-.--.", ")": "-.--.-",
    "&": ".-...", ":": "---...", ";": "-.-.-.", "=": "-...-",
    "+": ".-.-.", "-": "-....-", "_": "..--.-", '"': ".-..-.",
    "$": "...-..-", "@": ".--.-.",
}
MORSE_TO_CHAR = {code: char for char, code in CHAR_TO_MORSE.items()}

# Run-together procedural signals, written <SOS> etc. in plain text.
PROSIGNS = {
    "SOS": "...---...",
    "AR": ".-.-.",
    "SK": "...-.-",
    "BT": "-...-",
    "KN": "-.--.",
    "CT": "-.-.-",
}
_PROSIGN_BY_CODE = {code: name for name, code in PROSIGNS.items()}


def _tokens(text):
    """Split text into (is_prosign, token) pieces, validating input."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}")
    pieces = []
    i = 0
    upper = text.upper()
    while i < len(upper):
        char = upper[i]
        if char == "<":
            end = upper.find(">", i)
            if end == -1:
                raise ValueError(f"unterminated prosign at position {i}")
            name = upper[i + 1:end]
            if name not in PROSIGNS:
                raise ValueError(
                    f"unknown prosign <{name}>; known: "
                    f"{', '.join(sorted(PROSIGNS))}")
            pieces.append((True, name))
            i = end + 1
        elif char.isspace():
            pieces.append((False, " "))
            i += 1
        elif char in CHAR_TO_MORSE:
            pieces.append((False, char))
            i += 1
        else:
            raise ValueError(
                f"character {text[i]!r} at position {i} has no Morse code")
    return pieces


def encode(text):
    """Encode text to Morse: letters space-separated, words ``/``.

    Case-insensitive; runs of whitespace collapse to one word break.
    Prosigns may be written ``<SOS>``.  Unknown characters raise
    ``ValueError`` naming the character and its position.
    """
    words = [[]]
    for is_prosign, token in _tokens(text):
        if token == " ":
            if words[-1]:
                words.append([])
        elif is_prosign:
            words[-1].append(PROSIGNS[token])
        else:
            words[-1].append(CHAR_TO_MORSE[token])
    return " / ".join(" ".join(word) for word in words if word)


def decode(morse):
    """Decode Morse back to uppercase text.

    Letters are space-separated and words separated by ``/`` (extra
    whitespace is tolerated).  Prosign signals decode as ``<SOS>``
    style tokens.  Unknown codes raise ``ValueError``.
    """
    if not isinstance(morse, str):
        raise ValueError(f"morse must be a str, got {type(morse).__name__}")
    words = []
    for word in morse.split("/"):
        letters = []
        for code in word.split():
            if set(code) - {".", "-"}:
                raise ValueError(
                    f"invalid Morse code {code!r}: only '.' and '-' allowed")
            if code in MORSE_TO_CHAR:
                letters.append(MORSE_TO_CHAR[code])
            elif code in _PROSIGN_BY_CODE:
                letters.append(f"<{_PROSIGN_BY_CODE[code]}>")
            else:
                raise ValueError(f"unknown Morse code: {code!r}")
        if letters:
            words.append("".join(letters))
    return " ".join(words)


def unit_ms(wpm):
    """Duration of one dit unit in milliseconds at *wpm* (PARIS)."""
    if isinstance(wpm, bool) or not isinstance(wpm, (int, float)):
        raise ValueError(f"wpm must be a number, got {type(wpm).__name__}")
    if wpm <= 0:
        raise ValueError(f"wpm must be positive, got {wpm}")
    return 1200.0 / wpm


def wpm_from_unit_ms(milliseconds):
    """Inverse of :func:`unit_ms`."""
    if isinstance(milliseconds, bool) or \
            not isinstance(milliseconds, (int, float)):
        raise ValueError(
            f"milliseconds must be a number, got {type(milliseconds).__name__}")
    if milliseconds <= 0:
        raise ValueError(f"milliseconds must be positive, got {milliseconds}")
    return 1200.0 / milliseconds


def timing_units(text):
    """Keying signal as ``(is_on, units)`` runs for *text*.

    Dit 1, dah 3, gap inside a character 1, between letters 3,
    between words 7.  Consecutive runs alternate on/off and there is
    no leading or trailing silence.
    """
    words = [[]]
    for is_prosign, token in _tokens(text):
        if token == " ":
            if words[-1]:
                words.append([])
        elif is_prosign:
            words[-1].append(PROSIGNS[token])
        else:
            words[-1].append(CHAR_TO_MORSE[token])
    runs = []
    for word_index, word in enumerate(w for w in words if w):
        if word_index:
            runs.append((False, 7))
        for letter_index, code in enumerate(word):
            if letter_index:
                runs.append((False, 3))
            for element_index, element in enumerate(code):
                if element_index:
                    runs.append((False, 1))
                runs.append((True, 1 if element == "." else 3))
    return runs


def signal_durations(text, wpm=20):
    """Keying signal as ``(is_on, duration_ms)`` runs at *wpm*."""
    unit = unit_ms(wpm)
    return [(is_on, units * unit) for is_on, units in timing_units(text)]


def total_duration_ms(text, wpm=20):
    """Total keying time of *text* in milliseconds at *wpm*."""
    return sum(duration for _, duration in signal_durations(text, wpm))


encode_morse = encode
decode_morse = decode
