# Cipher Suite

Classical ciphers: Caesar (with a brute-force cracker), Vigenere and
Atbash. Each cipher encrypts and decrypts; the Caesar cracker tries
all 26 shifts and scores each candidate with a chi-squared test
against English letter frequencies.

## How it works

- **Caesar** — every letter shifts by a fixed amount (wraps at `z`);
  non-letters are left unchanged. Case is preserved.
- **Vigenere** — each letter shifts by the matching letter of a
  repeating keyword (`a` = 0, `b` = 1, ...). The key only advances
  on letters, so spaces and punctuation do not desync it.
- **Atbash** — mirrors the alphabet (`a`<->`z`, `b`<->`y`, ...).
  It is its own inverse: applying it twice returns the original.
- **Crack** — decrypts with every shift 0–25, scores each result by
  chi-squared distance from English letter frequencies, and returns
  the lowest-scoring (most English-like) shift and plaintext.

## Run

```bash
python cipher_suite/demo.py
python -m pytest tests/test_cipher_suite.py
```

## Example output

```
Caesar (shift 7): Aol xbpjr iyvdu mve qbtwz vcly aol shgf kvn
Caesar round-trip exact: True
Cracked shift: 7 (true shift 7)
Cracked plaintext: The quick brown fox jumps over the lazy dog
Crack recovered the true shift: True
Crack recovered the plaintext: True
Vigenere (key 'lemon'): Elq ehtgw pezaz tbi ngacd shse elq znkc pct
Vigenere round-trip exact: True
Atbash: Gsv jfrxp yildm ulc qfnkh levi gsv ozab wlt
Atbash round-trip exact: True
```

## API

- `caesar_encrypt(text, shift)`, `caesar_decrypt(text, shift)`
- `vigenere_encrypt(text, key)`, `vigenere_decrypt(text, key)`
- `atbash(text)`
- `crack_caesar(ciphertext)` — `(best_shift, plaintext, scores)`

Empty text, a non-integer shift, an empty or non-alphabetic Vigenere
key, and ciphertext with no letters all raise `ValueError`/`TypeError`
with a clear message.
