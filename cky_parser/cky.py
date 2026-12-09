"""CKY chart parser for grammars in Chomsky Normal Form (CNF).

Grammar format: ``{nonterminal: [rhs, ...]}`` where each rhs is either
a single terminal string (``"dog"`` or ``("dog",)``) or a pair of
nonterminals (``("NP", "VP")``).  Parse trees are nested tuples
``(label, child, ...)`` with terminal strings as leaves.
"""

__all__ = ["CKYParser", "format_tree", "EXAMPLE_GRAMMAR"]

EXAMPLE_GRAMMAR = {
    "S": [("NP", "VP")],
    "NP": [("Det", "N"), ("NP", "PP")],
    "VP": [("V", "NP"), ("VP", "PP")],
    "PP": [("P", "NP")],
    "Det": ["the", "a"],
    "N": ["dog", "cat", "park", "telescope"],
    "V": ["saw", "chased"],
    "P": ["in", "with"],
}


def format_tree(tree):
    """Render a parse tree as a bracketed string, e.g. ``(S (NP ...) ...)``."""
    if isinstance(tree, str):
        return tree
    if not isinstance(tree, tuple) or not tree:
        raise ValueError("tree must be a non-empty tuple or a string")
    return "(" + tree[0] + " " + " ".join(format_tree(c) for c in tree[1:]) + ")"


class CKYParser:
    """CKY recogniser / parser / parse counter for a CNF grammar."""

    def __init__(self, grammar, start="S"):
        if not isinstance(grammar, dict) or not grammar:
            raise ValueError("grammar must be a non-empty dict")
        if start not in grammar:
            raise ValueError(f"start symbol {start!r} not in grammar")
        self.start = start
        self.nonterminals = set(grammar)
        self.terminal_rules = {}   # word -> {lhs}
        self.binary_rules = []     # (lhs, left, right)
        for lhs, rhss in grammar.items():
            if not isinstance(lhs, str) or not lhs:
                raise ValueError("nonterminals must be non-empty strings")
            if not rhss:
                raise ValueError(f"nonterminal {lhs!r} has no productions")
            for rhs in rhss:
                if isinstance(rhs, str):
                    rhs = (rhs,)
                rhs = tuple(rhs)
                if len(rhs) == 1:
                    if rhs[0] in self.nonterminals:
                        raise ValueError(
                            f"unary rule {lhs} -> {rhs[0]} is not CNF")
                    if not isinstance(rhs[0], str) or not rhs[0]:
                        raise ValueError("terminals must be non-empty strings")
                    self.terminal_rules.setdefault(rhs[0], set()).add(lhs)
                elif len(rhs) == 2:
                    if any(sym not in self.nonterminals for sym in rhs):
                        raise ValueError(
                            f"binary rule {lhs} -> {rhs} must use nonterminals")
                    self.binary_rules.append((lhs, rhs[0], rhs[1]))
                else:
                    raise ValueError(
                        f"production {lhs} -> {rhs} is not CNF "
                        "(rhs must be 1 terminal or 2 nonterminals)")

    # -- chart ------------------------------------------------------------
    def _chart(self, tokens):
        """chart[i][j] = {nonterminal: [(split, left, right), ...]}.

        Span is tokens[i:j].  Terminal spans store ``[(None, word, None)]``.
        """
        n = len(tokens)
        chart = [[dict() for _ in range(n + 1)] for _ in range(n)]
        for i, word in enumerate(tokens):
            for lhs in self.terminal_rules.get(word, ()):
                chart[i][i + 1].setdefault(lhs, []).append((None, word, None))
        for span in range(2, n + 1):
            for i in range(n - span + 1):
                j = i + span
                cell = chart[i][j]
                for split in range(i + 1, j):
                    left, right = chart[i][split], chart[split][j]
                    if not left or not right:
                        continue
                    for lhs, b, c in self.binary_rules:
                        if b in left and c in right:
                            cell.setdefault(lhs, []).append((split, b, c))
        return chart

    @staticmethod
    def _tokens(sentence):
        if isinstance(sentence, str):
            tokens = sentence.split()
        else:
            tokens = list(sentence)
        if not tokens:
            raise ValueError("sentence must contain at least one token")
        if any(not isinstance(t, str) or not t for t in tokens):
            raise ValueError("tokens must be non-empty strings")
        return tokens

    def recognize(self, sentence):
        """True if *sentence* (string or token list) is in the language."""
        tokens = self._tokens(sentence)
        chart = self._chart(tokens)
        return self.start in chart[0][len(tokens)]

    def count_parses(self, sentence):
        """Number of distinct parse trees (DP count, no enumeration)."""
        tokens = self._tokens(sentence)
        chart = self._chart(tokens)
        memo = {}

        def count(i, j, lhs):
            key = (i, j, lhs)
            if key not in memo:
                total = 0
                for split, b, c in chart[i][j].get(lhs, []):
                    total += 1 if split is None else count(i, split, b) * count(split, j, c)
                memo[key] = total
            return memo[key]

        return count(0, len(tokens), self.start)

    def parse(self, sentence, max_parses=100):
        """All parse trees for *sentence* (up to *max_parses*); [] if none."""
        if isinstance(max_parses, bool) or not isinstance(max_parses, int) \
                or max_parses < 1:
            raise ValueError("max_parses must be a positive integer")
        tokens = self._tokens(sentence)
        chart = self._chart(tokens)
        results = []

        def build(i, j, lhs):
            trees = []
            for split, b, c in chart[i][j].get(lhs, []):
                if split is None:
                    trees.append((lhs, b))
                else:
                    for left in build(i, split, b):
                        for right in build(split, j, c):
                            trees.append((lhs, left, right))
                            if len(trees) >= max_parses:
                                return trees
            return trees

        if self.start in chart[0][len(tokens)]:
            results = build(0, len(tokens), self.start)[:max_parses]
        return results
