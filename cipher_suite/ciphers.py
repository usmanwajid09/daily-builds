"""Classical ciphers: Caesar, Vigenere and Atbash.

Caesar shifts letters by a fixed amount; Vigenere shifts each letter by
a repeating keyword; Atbash mirrors the alphabet (a<->z). A Caesar
cracker scores every shift with a chi-squared test against English
letter frequencies and returns the most likely plaintext.
"""

import string

_ALPHABET = string.ascii_lowercase

# English letter frequencies (percent), a-z.
_ENGLISH_FREQ = [
    8.17, 1.49, 2.78, 4.25, 12.70, 2.23, 2.02, 6.09, 6.97, 0.15,
    0.77, 4.03, 2.41, 6.75, 7.51, 1.93, 0.10, 5.99, 6.33, 9.06,
    2.76, 0.98, 2.36, 0.15, 1.97, 0.07,
]


def _validate_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string, got %s" % type(text).__name__)
    if not text:
        raise ValueError("text must not be empty")


def _validate_shift(shift):
    if not isinstance(shift, int) or isinstance(shift, bool):
        raise TypeError("shift must be an integer, got %s"
                        % type(shift).__name__)
    return shift % 26


def _shift_char(ch, shift):
    if ch.isalpha():
        base = ord("A") if ch.isupper() else ord("a")
        return chr((ord(ch) - base + shift) % 26 + base)
    return ch


def caesar_encrypt(text, shift):
    """Encrypt *text* with a Caesar shift (non-letters are unchanged)."""
    _validate_text(text)
    shift = _validate_shift(shift)
    return "".join(_shift_char(ch, shift) for ch in text)


def caesar_decrypt(text, shift):
    """Decrypt Caesar ciphertext produced with *shift*."""
    _validate_text(text)
    shift = _validate_shift(shift)
    return "".join(_shift_char(ch, -shift) for ch in text)


def _validate_key(key):
    if not isinstance(key, str):
        raise TypeError("key must be a string, got %s" % type(key).__name__)
    if not key:
        raise ValueError("key must not be empty")
    if not key.isalpha():
        raise ValueError("key must contain only letters, got %r" % key)
    return key.lower()


def vigenere_encrypt(text, key):
    """Encrypt *text* with the Vigenere cipher using *key*."""
    _validate_text(text)
    key = _validate_key(key)
    shifts = [ord(k) - ord("a") for k in key]
    out = []
    key_index = 0
    for ch in text:
        if ch.isalpha():
            out.append(_shift_char(ch, shifts[key_index % len(shifts)]))
            key_index += 1
        else:
            out.append(ch)
    return "".join(out)


def vigenere_decrypt(text, key):
    """Decrypt Vigenere ciphertext produced with *key*."""
    _validate_text(text)
    key = _validate_key(key)
    shifts = [ord(k) - ord("a") for k in key]
    out = []
    key_index = 0
    for ch in text:
        if ch.isalpha():
            out.append(_shift_char(ch, -shifts[key_index % len(shifts)]))
            key_index += 1
        else:
            out.append(ch)
    return "".join(out)


def atbash(text):
    """Apply the Atbash cipher (a<->z, b<->y, ...). It is its own inverse."""
    _validate_text(text)
    table = str.maketrans(
        string.ascii_lowercase + string.ascii_uppercase,
        string.ascii_lowercase[::-1] + string.ascii_uppercase[::-1],
    )
    return text.translate(table)


def _chi_squared(text):
    """Chi-squared distance of *text*'s letter counts from English."""
    letters = [ch for ch in text.lower() if ch in _ALPHABET]
    total = len(letters)
    if total == 0:
        return float("inf")
    score = 0.0
    for i, letter in enumerate(_ALPHABET):
        observed = letters.count(letter)
        expected = total * _ENGLISH_FREQ[i] / 100.0
        score += (observed - expected) ** 2 / expected
    return score


def crack_caesar(ciphertext):
    """Brute-force every Caesar shift; return (best_shift, plaintext, scores).

    *scores* maps each shift 0-25 to its chi-squared score (lower = more
    English-like). The best shift is the one with the lowest score.
    """
    _validate_text(ciphertext)
    if not any(ch.isalpha() for ch in ciphertext):
        raise ValueError("ciphertext must contain at least one letter")
    scores = {}
    for shift in range(26):
        plain = caesar_decrypt(ciphertext, shift)
        scores[shift] = _chi_squared(plain)
    best_shift = min(scores, key=scores.get)
    return best_shift, caesar_decrypt(ciphertext, best_shift), scores


__all__ = [
    "atbash",
    "caesar_decrypt",
    "caesar_encrypt",
    "crack_caesar",
    "vigenere_decrypt",
    "vigenere_encrypt",
]
