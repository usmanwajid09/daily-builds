"""Demo: train Kneser-Ney on the toy corpus and inspect it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kneser_ney_smoothing.kneser_ney import CORPUS, KneserNeyBigram


def main():
    model = KneserNeyBigram(CORPUS)
    print(f"vocabulary: {len(model.vocabulary)} tokens, "
          f"{len(model.bigram_counts)} distinct bigrams")
    print(f"P(cat | the) = {model.probability('cat', 'the'):.4f}, "
          f"P(dog | the) = {model.probability('dog', 'the'):.4f}, "
          f"P(sat | the) = {model.probability('sat', 'the'):.4f} (unseen bigram)")
    print(f"perplexity on training corpus: {model.perplexity(CORPUS):.2f}")
    print("greedy generation:", " ".join(model.generate()) or "(empty)")
    return model


if __name__ == "__main__":
    main()
