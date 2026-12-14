"""Demo: Zipf's law fit on a short paragraph of English text."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zipf_law_analyzer.zipf_law_analyzer import analyze_zipf

TEXT = """
the quick brown fox jumps over the lazy dog and the dog does not move
the fox runs to the river and the dog runs after the fox but the river
is wide and the fox is quick so the dog gives up and sleeps under the
tree while the fox watches the dog from the other side of the river
"""


def main():
    result = analyze_zipf(TEXT, top_n=8)
    print(f"tokens {result['total_tokens']}  "
          f"vocabulary {result['vocabulary_size']}  "
          f"hapax ratio {result['hapax_ratio']:.3f}")
    print(f"exponent {result['exponent']:.3f}  "
          f"constant {result['constant']:.2f}  "
          f"R^2 {result['r_squared']:.4f}")
    print(f"{'rank':>4} {'word':<10} {'freq':>5} {'expected':>9}")
    for row in result["table"]:
        print(f"{row['rank']:>4} {row['word']:<10} {row['frequency']:>5} "
              f"{row['expected_frequency']:>9.2f}")
    return result


if __name__ == "__main__":
    main()
