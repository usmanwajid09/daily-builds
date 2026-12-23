"""Tests for morse_code_codec (encode/decode, prosigns, timing)."""

import os
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from morse_code_codec.morse_code_codec import (
    CHAR_TO_MORSE,
    MORSE_TO_CHAR,
    PROSIGNS,
    decode,
    encode,
    signal_durations,
    timing_units,
    total_duration_ms,
    unit_ms,
    wpm_from_unit_ms,
)


def test_sos_and_hello_world():
    assert encode("SOS") == "... --- ..."
    assert decode("... --- ...") == "SOS"
    assert encode("HELLO WORLD") == \
        ".... . .-.. .-.. --- / .-- --- .-. .-.. -.."
    assert decode(".... . .-.. .-.. --- / .-- --- .-. .-.. -..") == \
        "HELLO WORLD"


def test_alphabet_and_digits():
    expected = {
        "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
        "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
        "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
        "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
        "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
        "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
        "3": "...--", "4": "....-", "5": ".....", "6": "-....",
        "7": "--...", "8": "---..", "9": "----.",
    }
    for char, code in expected.items():
        assert CHAR_TO_MORSE[char] == code
        assert encode(char) == code
        assert decode(code) == char


def test_punctuation():
    assert encode(".") == ".-.-.-"
    assert encode(",") == "--..--"
    assert encode("?") == "..--.."
    assert encode("WHAT?") == ".-- .... .- - ..--.."
    assert decode(encode("RST 599.")) == "RST 599."
    assert decode(encode("A/B")) == "A/B"


def test_case_insensitive_and_whitespace():
    assert encode("hello") == encode("HELLO")
    assert encode("Hello   World") == encode("HELLO WORLD")
    assert encode("  SOS  ") == "... --- ..."
    assert encode("") == ""
    assert decode("") == ""
    assert decode("  ...   ---   ...  ") == "SOS"


def test_full_round_trip():
    text = "THE QUICK BROWN FOX JUMPS OVER 13 LAZY DOGS"
    assert decode(encode(text)) == text
    for char in string.ascii_uppercase + string.digits:
        assert decode(encode(char)) == char


def test_tables_are_inverse_and_unique():
    assert len(CHAR_TO_MORSE) == len(MORSE_TO_CHAR)
    for char, code in CHAR_TO_MORSE.items():
        assert MORSE_TO_CHAR[code] == char
        assert set(code) <= {".", "-"}


def test_prosigns():
    assert encode("<SOS>") == "...---..."
    assert decode("...---...") == "<SOS>"
    assert encode("<SK>") == PROSIGNS["SK"]
    assert decode(encode("CQ <SK>")) == "CQ <SK>"
    assert encode("<sos>") == "...---..."   # case-insensitive
    with pytest.raises(ValueError, match="unknown prosign"):
        encode("<XX>")
    with pytest.raises(ValueError, match="unterminated"):
        encode("<SOS")


def test_unknown_character_rejected():
    with pytest.raises(ValueError, match="no Morse code"):
        encode("HELLO~WORLD")
    with pytest.raises(ValueError, match="position 2"):
        encode("AB#")
    with pytest.raises(ValueError):
        encode(123)


def test_unknown_code_rejected():
    with pytest.raises(ValueError, match="unknown Morse code"):
        decode(".-.-.-.-")
    with pytest.raises(ValueError, match="only"):
        decode("... x ...")
    with pytest.raises(ValueError):
        decode(None)


def test_unit_ms_conversion():
    assert unit_ms(20) == 60.0
    assert unit_ms(5) == 240.0
    assert unit_ms(60) == 20.0
    assert wpm_from_unit_ms(60) == 20.0
    assert wpm_from_unit_ms(unit_ms(13)) == pytest.approx(13)
    with pytest.raises(ValueError):
        unit_ms(0)
    with pytest.raises(ValueError):
        unit_ms(-5)
    with pytest.raises(ValueError):
        wpm_from_unit_ms(0)


def test_timing_units_single_letters():
    assert timing_units("E") == [(True, 1)]
    assert timing_units("T") == [(True, 3)]
    assert timing_units("A") == [(True, 1), (False, 1), (True, 3)]
    assert timing_units("EE") == [(True, 1), (False, 3), (True, 1)]
    assert timing_units("E E") == [(True, 1), (False, 7), (True, 1)]
    assert timing_units("") == []


def test_timing_units_paris_is_43_units():
    # PARIS is the WPM reference word: 43 units of keying, +7 word
    # gap = 50 units per word.
    runs = timing_units("PARIS")
    assert sum(units for _, units in runs) == 43
    assert all(runs[i][0] != runs[i + 1][0] for i in range(len(runs) - 1))
    assert runs[0][0] is True and runs[-1][0] is True


def test_signal_durations():
    assert signal_durations("E", wpm=20) == [(True, 60.0)]
    assert signal_durations("T", wpm=20) == [(True, 180.0)]
    assert signal_durations("A", wpm=10) == \
        [(True, 120.0), (False, 120.0), (True, 360.0)]
    assert total_duration_ms("PARIS", 20) == 43 * 60.0
    assert total_duration_ms("", 20) == 0.0
    # Doubling speed halves the time.
    assert total_duration_ms("SOS", 40) == \
        pytest.approx(total_duration_ms("SOS", 20) / 2)


def test_timing_validation():
    with pytest.raises(ValueError, match="no Morse code"):
        timing_units("A~B")
    with pytest.raises(ValueError):
        signal_durations("SOS", wpm=0)
    with pytest.raises(ValueError):
        total_duration_ms("SOS", wpm="fast")
