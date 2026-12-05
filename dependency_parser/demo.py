"""Demo: oracle-guided shift-reduce dependency parsing.

Parses each built-in example sentence with the arc-standard parser
and prints the result as CoNLL-style lines plus the number of
transitions used (a correct arc-standard parse takes 2n steps
for n tokens: n SHIFTs plus n arcs, counting the root arc).
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dependency_parser.parser import EXAMPLES, is_valid_tree, parse_sentence, to_conll


def main():
    for sentence in EXAMPLES:
        tokens, arcs, transitions = parse_sentence(sentence)
        print(f"Sentence: {sentence}")
        print(f"Transitions used: {len(transitions)} "
              f"(expected {2 * len(tokens)} for {len(tokens)} tokens)")
        print(f"Valid tree: {is_valid_tree(arcs, len(tokens))}")
        print(to_conll(tokens, arcs))
        print()


if __name__ == "__main__":
    main()
