"""Demo: augment one sentence into four variants.

Prints the original sentence and four augmented variants, then checks
that every variant still contains the key content words (python,
programming, learning).
"""

import os
import sys

# Allow running as a plain script (`python text_augmentation/demo.py`):
# make the repo root importable so `text_augmentation` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_augmentation.model import (
    DEMO_KEEP_WORDS,
    DEMO_SENTENCE,
    TextAugmenter,
)


def main():
    augmenter = TextAugmenter(seed=42)
    variants = augmenter.augment(DEMO_SENTENCE, n=4,
                                 keep_words=DEMO_KEEP_WORDS)
    print(f"original: {DEMO_SENTENCE}")
    for i, variant in enumerate(variants, 1):
        kept = all(word in variant.lower() for word in DEMO_KEEP_WORDS)
        print(f"  variant {i}: {variant}")
        print(f"    key words kept: {kept}")
    return variants


if __name__ == "__main__":
    main()
