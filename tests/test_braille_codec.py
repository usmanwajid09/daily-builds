"""Tests for braille_codec."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from braille_codec.braille_codec import (
    CAPITAL_SIGN,
    LETTER_SIGN,
    LETTERS,
    NUMBER_SIGN,
    cell_to_unicode,
    decode,
    decode_unicode,
    encode,
    encode_unicode,
    render_ascii,
    unicode_to_cell,
)


def test_known_letter_cells():
    assert encode("a") == [(1,)]
    assert encode("f") == [(1, 2, 4)]
    assert encode("z") == [(1, 3, 5, 6)]
    assert len(LETTERS) == 26
    assert len(set(LETTERS.values())) == 26


def test_round_trip_alphabet_and_sentence():
    assert decode(encode("abcdefghijklmnopqrstuvwxyz")) == \
        "abcdefghijklmnopqrstuvwxyz"
    text = "the quick brown fox jumps over the lazy dog."
    assert decode(encode(text)) == text


def test_capital_sign():
    assert encode("Hi") == [CAPITAL_SIGN, (1, 2, 5), (2, 4)]
    assert decode(encode("Hello World")) == "Hello World"
    assert decode(encode("ABC")) == "ABC"


def test_number_sign_and_digits():
    assert encode("42") == [NUMBER_SIGN, LETTERS["d"], LETTERS["b"]]
    assert decode(encode("0123456789")) == "0123456789"
    assert decode(encode("room 101 is on floor 2")) == \
        "room 101 is on floor 2"


def test_number_mode_ends_at_space_and_punctuation():
    # After a space, a-j are letters again, not digits.
    assert decode(encode("3 cats")) == "3 cats"
    # Punctuation ends number mode; a following digit re-opens it.
    assert decode(encode("3.5")) == "3.5"
    assert encode("3.5").count(NUMBER_SIGN) == 2


def test_letter_sign_for_digit_then_letter():
    cells = encode("3a")
    assert LETTER_SIGN in cells
    assert decode(cells) == "3a"
    assert decode(encode("gate 9b, seat 12c")) == "gate 9b, seat 12c"


def test_punctuation_round_trip():
    text = "wait, really? yes; no: it's fine! well-known."
    assert decode(encode(text)) == text


def test_spaces_and_newlines():
    assert encode("a b") == [(1,), (), (1, 2)]
    assert encode("a\nb") == [(1,), None, (1, 2)]
    assert decode(encode("line one\nline two")) == "line one\nline two"
    assert encode("") == [] and decode([]) == ""


def test_unicode_block_offsets():
    assert cell_to_unicode((1,)) == "⠁"        # U+2801
    assert cell_to_unicode(()) == "⠀"           # U+2800 blank
    assert cell_to_unicode(NUMBER_SIGN) == "⠼"  # dots 3,4,5,6
    assert unicode_to_cell("⠁") == (1,)
    assert encode_unicode("hi") == "⠓⠊"
    assert decode_unicode(encode_unicode("Hello 42!")) == "Hello 42!"


def test_render_ascii_shape():
    art = render_ascii("a")
    assert art.splitlines() == ["o.", "..", ".."]
    rows = render_ascii("hi").splitlines()
    assert len(rows) == 3
    assert all(len(row) == 5 for row in rows)  # 2 cells + separator
    assert render_ascii("a\nb").count("\n\n") == 1


def test_unsupported_character_rejected():
    with pytest.raises(ValueError, match="unsupported character"):
        encode("hello @ home")
    with pytest.raises(ValueError, match="position 2"):
        encode("ab€")
    with pytest.raises(ValueError):
        encode(42)


def test_decode_rejects_bad_cells():
    with pytest.raises(ValueError, match="unknown braille cell"):
        decode([(1, 2, 3, 4, 5, 6)])
    with pytest.raises(ValueError, match="invalid dot"):
        decode([(7,)])
    with pytest.raises(ValueError, match="duplicate"):
        decode([(1, 1)])
    with pytest.raises(ValueError):
        decode("⠁")  # string input belongs to decode_unicode


def test_decode_rejects_dangling_signs():
    with pytest.raises(ValueError, match="capital sign"):
        decode([CAPITAL_SIGN])
    with pytest.raises(ValueError, match="capital sign"):
        decode([CAPITAL_SIGN, ()])
    with pytest.raises(ValueError, match="number sign"):
        decode([NUMBER_SIGN, LETTERS["k"]])  # k is not a digit cell
    with pytest.raises(ValueError, match="letter sign"):
        decode([LETTER_SIGN, LETTERS["a"]])


def test_unicode_rejects_non_braille():
    with pytest.raises(ValueError, match="not a 6-dot braille"):
        unicode_to_cell("a")
    with pytest.raises(ValueError):
        unicode_to_cell("⠁⠃")  # more than one character
    with pytest.raises(ValueError):
        decode_unicode("hello")


def test_capital_after_digit_and_mixed():
    assert decode(encode("flight BA249")) == "flight BA249"
    assert decode(encode("in 2026, ok")) == "in 2026, ok"
