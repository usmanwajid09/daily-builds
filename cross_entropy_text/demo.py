"""Demo: which corpus better predicts a held-out sentence?"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cross_entropy_text.cross_entropy_text import BigramModel, compare_corpora

SPORTS = ("the team won the match and the fans cheered the goal "
          "the coach praised the team after the match")
COOKING = ("add the flour and stir the mixture then bake the cake "
           "in the oven until the top is golden")
EVAL = "the team won the match"


def main():
    result = compare_corpora(SPORTS, COOKING, EVAL)
    print(f"eval: {EVAL!r}")
    for label, name in (("a", "sports "), ("b", "cooking")):
        stats = result[label]
        print(f"  {name} cross-entropy={stats['cross_entropy']:.3f} bits"
              f"  perplexity={stats['perplexity']:.2f}")
    print("better corpus:", result["better"])
    model = BigramModel(alpha=1.0).train(SPORTS)
    print("P(team | the) =", round(model.probability("the", "team"), 3))
    return result


if __name__ == "__main__":
    main()
