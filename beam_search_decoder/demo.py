"""Demo: beam search beats greedy on the toy transition table."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from beam_search_decoder.beam_search import TOY_TABLE, beam_search, greedy_decode, transition_step_fn


def main():
    step_fn = transition_step_fn(TOY_TABLE)
    greedy = greedy_decode(step_fn)
    print(f"greedy: {' '.join(greedy.tokens)} (prob {math.exp(greedy.score):.3f})")
    results = beam_search(step_fn, beam_width=3)
    print("beam search (width 3):")
    for rank, hyp in enumerate(results, 1):
        print(f"  {rank}. {' '.join(hyp.tokens)} (prob {math.exp(hyp.score):.3f})")
    return results


if __name__ == "__main__":
    main()
