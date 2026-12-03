import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for cipher_suite.ciphers."""

import pytest

from cipher_suite.ciphers import (
    atbash,
    caesar_decrypt,
    caesar_encrypt,
    crack_caesar,
    vigenere_decrypt,
    vigenere_encrypt,
)

SENTENCE = "The quick brown fox jumps over the lazy dog"


def test_caesar_round_trip():
    for shift in (1, 7, 13, 25):
        assert caesar_decrypt(caesar_encrypt(SENTENCE, shift), shift) == SENTENCE


def test_caesar_known_value():
    assert caesar_encrypt("abc XYZ", 3) == "def ABC"


def test_caesar_shift_wraps():
    assert caesar_encrypt("abc", 26) == "abc"
    assert caesar_encrypt("abc", 29) == caesar_encrypt("abc", 3)


def test_caesar_negative_shift():
    assert caesar_encrypt("def", -3) == "abc"


def test_caesar_keeps_non_letters():
    assert caesar_encrypt("Hello, World! 123", 5) == "Mjqqt, Btwqi! 123"


def test_caesar_rejects_empty():
    with pytest.raises(ValueError):
        caesar_encrypt("", 3)


def test_caesar_rejects_non_integer_shift():
    with pytest.raises(TypeError):
        caesar_encrypt("abc", 2.5)


def test_vigenere_round_trip():
    for key in ("lemon", "KEY", "a"):
        assert vigenere_decrypt(vigenere_encrypt(SENTENCE, key), key) == SENTENCE


def test_vigenere_known_value():
    assert vigenere_encrypt("attackatdawn", "lemon") == "lxfopvefrnhr"


def test_vigenere_key_only_advances_on_letters():
    assert vigenere_encrypt("a b", "b") == "b c"


def test_vigenere_rejects_empty_key():
    with pytest.raises(ValueError):
        vigenere_encrypt("hello", "")


def test_vigenere_rejects_non_alpha_key():
    with pytest.raises(ValueError):
        vigenere_encrypt("hello", "k3y")


def test_atbash_is_its_own_inverse():
    assert atbash(atbash(SENTENCE)) == SENTENCE


def test_atbash_known_value():
    assert atbash("abc XYZ") == "zyx CBA"


def test_crack_recovers_shift_7():
    ciphertext = caesar_encrypt(SENTENCE, 7)
    shift, plaintext, _scores = crack_caesar(ciphertext)
    assert shift == 7
    assert plaintext == SENTENCE


def test_crack_recovers_other_shifts():
    for shift in (3, 13, 19):
        ciphertext = caesar_encrypt(SENTENCE, shift)
        found, plaintext, _ = crack_caesar(ciphertext)
        assert found == shift
        assert plaintext == SENTENCE


def test_crack_rejects_text_without_letters():
    with pytest.raises(ValueError):
        crack_caesar("12345 !!!")
