import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: Caesar, Vigenere and Atbash ciphers, plus a Caesar crack."""

from cipher_suite.ciphers import (
    atbash,
    caesar_decrypt,
    caesar_encrypt,
    crack_caesar,
    vigenere_decrypt,
    vigenere_encrypt,
)

SENTENCE = "The quick brown fox jumps over the lazy dog"
SHIFT = 7
KEY = "lemon"


def main():
    caesar = caesar_encrypt(SENTENCE, SHIFT)
    print("Caesar (shift %d): %s" % (SHIFT, caesar))
    print("Caesar round-trip exact: %s"
          % (caesar_decrypt(caesar, SHIFT) == SENTENCE))

    found_shift, cracked, _scores = crack_caesar(caesar)
    print("Cracked shift: %d (true shift %d)" % (found_shift, SHIFT))
    print("Cracked plaintext: %s" % cracked)
    print("Crack recovered the true shift: %s" % (found_shift == SHIFT))
    print("Crack recovered the plaintext: %s" % (cracked == SENTENCE))

    vig = vigenere_encrypt(SENTENCE, KEY)
    print("Vigenere (key %r): %s" % (KEY, vig))
    print("Vigenere round-trip exact: %s"
          % (vigenere_decrypt(vig, KEY) == SENTENCE))

    atb = atbash(SENTENCE)
    print("Atbash: %s" % atb)
    print("Atbash round-trip exact: %s" % (atbash(atb) == SENTENCE))


if __name__ == "__main__":
    main()
