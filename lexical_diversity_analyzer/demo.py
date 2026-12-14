"""Demo: lexical diversity of varied prose vs repetitive text."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lexical_diversity_analyzer.lexical_diversity_analyzer import (
    analyze_lexical_diversity,
)

VARIED = (
    "the old lighthouse keeper climbed the narrow spiral stairs each "
    "evening to light the great lamp above the harbour while fishing "
    "boats returned through silver mist and gulls circled overhead "
    "calling across the darkening water toward distant cliffs where "
    "waves broke against black rocks below the village"
)
REPETITIVE = "the cat sat on the mat and the cat sat on the mat " * 6


def main():
    for label, text in [("varied", VARIED), ("repetitive", REPETITIVE)]:
        r = analyze_lexical_diversity(text)
        print(f"{label:<11} tokens {r['tokens']:>3} types {r['types']:>3} "
              f"TTR {r['ttr']:.3f} MTLD {r['mtld']:.2f} "
              f"vocd-D {r['vocd_d']:.2f} YuleK {r['yules_k']:.1f} "
              f"HerdanC {r['herdans_c']:.3f}")
    return analyze_lexical_diversity(VARIED)


if __name__ == "__main__":
    main()
