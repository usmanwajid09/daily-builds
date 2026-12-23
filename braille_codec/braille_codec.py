"""Braille grade-1 (uncontracted) encode/decode, from scratch.

A braille cell is a 3x2 grid of dots, numbered::

    1 4
    2 5
    3 6

Letters a-j use only the top four dots; k-t add dot 3; u-z (except w)
add dots 3 and 6.  Two prefix cells change the meaning of what
follows: the *capital sign* (dot 6) upper-cases the next letter, and
the *number sign* (dots 3-4-5-6) turns a-j into digits 1-0 until a
space, newline or punctuation mark ends number mode.  A *letter sign*
(dots 5-6) ends number mode early, e.g. "3a" needs one or the "a"
would read back as another "1".

Cells are represented as tuples of dot numbers, e.g. ``(1, 2, 4)``
for "f"; a space is the empty cell ``()`` and a newline is ``None``.
Cells also map onto the Unicode Braille Patterns block: U+2800 plus
one bit per dot (dot 1 = 0x01, dot 2 = 0x02, ..., dot 6 = 0x20).

Supported text: a-z, A-Z, 0-9, space, newline, and the punctuation
``, ; : . ! ? ' -``.  Anything else raises ``ValueError`` naming the
character and its position -- grade-1 has no cell for it here.
"""

from __future__ import annotations

__all__ = [
    "LETTERS", "PUNCTUATION", "CAPITAL_SIGN", "NUMBER_SIGN", "LETTER_SIGN",
    "encode", "decode", "encode_unicode", "decode_unicode",
    "cell_to_unicode", "unicode_to_cell", "render_ascii",
]

LETTERS = {
    "a": (1,), "b": (1, 2), "c": (1, 4), "d": (1, 4, 5), "e": (1, 5),
    "f": (1, 2, 4), "g": (1, 2, 4, 5), "h": (1, 2, 5), "i": (2, 4),
    "j": (2, 4, 5), "k": (1, 3), "l": (1, 2, 3), "m": (1, 3, 4),
    "n": (1, 3, 4, 5), "o": (1, 3, 5), "p": (1, 2, 3, 4),
    "q": (1, 2, 3, 4, 5), "r": (1, 2, 3, 5), "s": (2, 3, 4),
    "t": (2, 3, 4, 5), "u": (1, 3, 6), "v": (1, 2, 3, 6),
    "w": (2, 4, 5, 6), "x": (1, 3, 4, 6), "y": (1, 3, 4, 5, 6),
    "z": (1, 3, 5, 6),
}
PUNCTUATION = {
    ",": (2,), ";": (2, 3), ":": (2, 5), ".": (2, 5, 6),
    "!": (2, 3, 5), "?": (2, 3, 6), "'": (3,), "-": (3, 6),
}
CAPITAL_SIGN = (6,)
NUMBER_SIGN = (3, 4, 5, 6)
LETTER_SIGN = (5, 6)
SPACE = ()

_DIGIT_TO_LETTER = dict(zip("1234567890", "abcdefghij"))
_LETTER_TO_DIGIT = {v: k for k, v in _DIGIT_TO_LETTER.items()}
_CELL_TO_LETTER = {cell: ch for ch, cell in LETTERS.items()}
_CELL_TO_PUNCT = {cell: ch for ch, cell in PUNCTUATION.items()}
_DOT_BIT = {1: 0x01, 2: 0x02, 3: 0x04, 4: 0x08, 5: 0x10, 6: 0x20}


def encode(text):
    """Encode *text* to a list of cells (dot tuples; ``None`` = newline)."""
    if not isinstance(text, str):
        raise ValueError(f"text must be str, got {type(text).__name__}")
    cells = []
    in_number = False
    for pos, ch in enumerate(text):
        if ch == "\n":
            cells.append(None)
            in_number = False
        elif ch == " ":
            cells.append(SPACE)
            in_number = False
        elif ch.isdigit() and ch in _DIGIT_TO_LETTER:
            if not in_number:
                cells.append(NUMBER_SIGN)
                in_number = True
            cells.append(LETTERS[_DIGIT_TO_LETTER[ch]])
        elif ch.lower() in LETTERS and ch.isalpha():
            if in_number and ch.lower() in _LETTER_TO_DIGIT:
                cells.append(LETTER_SIGN)  # else it would read as a digit
            in_number = False
            if ch.isupper():
                cells.append(CAPITAL_SIGN)
            cells.append(LETTERS[ch.lower()])
        elif ch in PUNCTUATION:
            cells.append(PUNCTUATION[ch])
            in_number = False
        else:
            raise ValueError(
                f"unsupported character {ch!r} at position {pos}; grade-1 "
                "here covers a-z, A-Z, 0-9, space, newline and , ; : . ! ? ' -")
    return cells


def _validate_cell(cell, pos):
    if cell is None:
        return None
    if isinstance(cell, (str, bytes)) or not hasattr(cell, "__iter__"):
        raise ValueError(f"cell at position {pos} must be a tuple of dot "
                         f"numbers or None, got {cell!r}")
    dots = tuple(cell)
    for dot in dots:
        if dot not in _DOT_BIT or isinstance(dot, bool):
            raise ValueError(f"invalid dot {dot!r} in cell at position {pos}; "
                             "dots are numbered 1-6")
    if len(set(dots)) != len(dots):
        raise ValueError(f"duplicate dots in cell at position {pos}: {dots!r}")
    return tuple(sorted(dots))


def decode(cells):
    """Decode a list of cells back to text (inverse of :func:`encode`)."""
    if isinstance(cells, (str, bytes)) or not hasattr(cells, "__iter__"):
        raise ValueError("cells must be an iterable of dot tuples; "
                         "use decode_unicode() for a Unicode braille string")
    cells = [_validate_cell(cell, i) for i, cell in enumerate(cells)]
    out = []
    in_number = False
    i = 0
    while i < len(cells):
        cell = cells[i]
        if cell is None:
            out.append("\n")
            in_number = False
        elif cell == SPACE:
            out.append(" ")
            in_number = False
        elif cell == CAPITAL_SIGN:
            nxt = cells[i + 1] if i + 1 < len(cells) else None
            if nxt not in _CELL_TO_LETTER:
                raise ValueError(f"capital sign at position {i} is not "
                                 "followed by a letter cell")
            out.append(_CELL_TO_LETTER[nxt].upper())
            in_number = False
            i += 1
        elif cell == NUMBER_SIGN:
            nxt = cells[i + 1] if i + 1 < len(cells) else None
            if nxt not in _CELL_TO_LETTER or \
                    _CELL_TO_LETTER[nxt] not in _LETTER_TO_DIGIT:
                raise ValueError(f"number sign at position {i} is not "
                                 "followed by a digit cell (a-j)")
            in_number = True
        elif cell == LETTER_SIGN:
            if not in_number:
                raise ValueError(f"letter sign at position {i} outside "
                                 "number mode")
            in_number = False
        elif in_number and cell in _CELL_TO_LETTER and \
                _CELL_TO_LETTER[cell] in _LETTER_TO_DIGIT:
            out.append(_LETTER_TO_DIGIT[_CELL_TO_LETTER[cell]])
        elif cell in _CELL_TO_LETTER:
            out.append(_CELL_TO_LETTER[cell])
            in_number = False
        elif cell in _CELL_TO_PUNCT:
            out.append(_CELL_TO_PUNCT[cell])
            in_number = False
        else:
            raise ValueError(f"unknown braille cell {cell!r} at position {i}")
        i += 1
    return "".join(out)


def cell_to_unicode(cell):
    """One cell -> its Unicode braille character (U+2800 block)."""
    cell = _validate_cell(cell, 0)
    if cell is None:
        return "\n"
    return chr(0x2800 + sum(_DOT_BIT[dot] for dot in cell))


def unicode_to_cell(ch):
    """One Unicode braille character -> its cell (dot tuple)."""
    if not isinstance(ch, str) or len(ch) != 1:
        raise ValueError(f"expected a single character, got {ch!r}")
    if ch == "\n":
        return None
    offset = ord(ch) - 0x2800
    if not 0 <= offset <= 0x3F:
        raise ValueError(f"{ch!r} is not a 6-dot braille pattern "
                         "(U+2800-U+283F)")
    return tuple(dot for dot in range(1, 7) if offset & _DOT_BIT[dot])


def encode_unicode(text):
    """Encode *text* directly to a Unicode braille string."""
    return "".join(cell_to_unicode(cell) for cell in encode(text))


def decode_unicode(text):
    """Decode a Unicode braille string back to text."""
    if not isinstance(text, str):
        raise ValueError(f"text must be str, got {type(text).__name__}")
    return decode([unicode_to_cell(ch) for ch in text])


def render_ascii(text):
    """Render *text* as 3-row ASCII dot patterns ('o' raised, '.' flat).

    Cells are separated by a space; each line of text becomes three
    rows of output, with a blank line between text lines.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be str, got {type(text).__name__}")
    lines = []
    for line in text.split("\n"):
        cells = encode(line)
        if not cells:
            lines.append("")
            continue
        rows = []
        for left, right in ((1, 4), (2, 5), (3, 6)):
            rows.append(" ".join(
                ("o" if left in cell else ".") + ("o" if right in cell else ".")
                for cell in cells))
        lines.append("\n".join(rows))
    return "\n\n".join(lines)
