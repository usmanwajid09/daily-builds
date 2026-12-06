"""Demo: character trigram model trained on a paragraph, then sampled.

The model learns spelling and word shapes at the character level, so
its samples look like English-ish text even though it has never seen a
word list.  Perplexity shows it scores real text far better than
unseen text.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from language_model_char import CharNGramLM

TRAINING_TEXT = (
    "the cat sat on the mat. the dog sat on the rug. "
    "the cat chased the dog and the dog chased the cat. "
    "the cat sat on the rug and the dog sat on the mat. "
    "the dog barked at the cat and the cat ran away. "
) * 3

SEEN = "the cat sat on the mat"
UNSEEN = "zqxj wkvb prmt glbd"


def main():
    lm = CharNGramLM(n=3, k=0.1)
    lm.fit(TRAINING_TEXT)
    print("Character trigram language model demo")
    print("=====================================")
    print()
    print(f"Trained on {len(TRAINING_TEXT)} characters, "
          f"vocab size: {lm.vocab_size}")
    print(f"P('e' | 'th') = {lm.prob('th', 'e'):.3f}")
    print(f"P('z' | 'th') = {lm.prob('th', 'z'):.3f}")
    print()
    print(f"Perplexity of seen text {SEEN!r}: {lm.perplexity(SEEN):.2f}")
    print(f"Perplexity of unseen text {UNSEEN!r}: {lm.perplexity(UNSEEN):.2f}")
    print()
    print("Samples (seeded, primed with 'the ', 60 chars each):")
    for seed in (4, 8):
        print(f"  seed {seed}: {lm.sample(60, seed=seed, start='the ')!r}")


if __name__ == "__main__":
    main()
