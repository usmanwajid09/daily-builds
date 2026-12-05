"""Shift-reduce dependency parser (arc-standard) from scratch.

A deterministic, oracle-guided transition-based parser: a stack, a
buffer and a set of arcs, driven by three transitions -- SHIFT,
LEFT-ARC(label) and RIGHT-ARC(label).  Standard library only.
"""

__all__ = [
    "Parser",
    "Transition",
    "parse",
    "parse_sentence",
    "oracle_action",
    "to_conll",
    "is_valid_tree",
    "validate_gold_arcs",
    "EXAMPLES",
    "ROOT",
]

ROOT = 0  # index of the artificial ROOT token; real tokens are 1-based

# Transition names.
SHIFT = "SHIFT"
LEFT_ARC = "LEFT-ARC"
RIGHT_ARC = "RIGHT-ARC"


class Transition:
    """One parser action: a name plus an optional dependency label."""

    __slots__ = ("name", "label")

    def __init__(self, name, label=None):
        if name not in (SHIFT, LEFT_ARC, RIGHT_ARC):
            raise ValueError(
                f"unknown transition {name!r}; expected SHIFT, "
                "LEFT-ARC or RIGHT-ARC"
            )
        if name == SHIFT and label is not None:
            raise ValueError("SHIFT takes no label")
        if name != SHIFT and (not isinstance(label, str) or not label):
            raise ValueError(f"{name} needs a non-empty string label")
        self.name = name
        self.label = label

    def __repr__(self):
        return f"Transition({self.name!r}, {self.label!r})"

    def __eq__(self, other):
        return (
            isinstance(other, Transition)
            and self.name == other.name
            and self.label == other.label
        )

    def __hash__(self):
        return hash((self.name, self.label))


def validate_tokens(tokens):
    """Check a token list; raise TypeError/ValueError with a clear message."""
    if not isinstance(tokens, (list, tuple)):
        raise TypeError(
            f"tokens must be a list of strings, got {type(tokens).__name__}"
        )
    if len(tokens) == 0:
        raise ValueError("cannot parse an empty token list")
    for i, tok in enumerate(tokens):
        if not isinstance(tok, str):
            raise TypeError(
                f"token {i} must be a string, got {type(tok).__name__}"
            )
        if not tok:
            raise ValueError(f"token {i} is an empty string")


def validate_gold_arcs(tokens, gold_arcs):
    """Check gold arcs against ``tokens``; return them as a normalised set.

    A gold arc is a ``(head, dependent, label)`` triple with 1-based token
    indices (``head == 0`` means ROOT).  The arcs must form a valid tree:
    every token has exactly one head, exactly one token is attached to
    ROOT, and there are no cycles.  Raises ValueError/TypeError otherwise.
    """
    validate_tokens(tokens)
    n = len(tokens)
    if gold_arcs is None:
        raise TypeError("gold_arcs must be an iterable of (head, dep, label)")
    try:
        arcs = list(gold_arcs)
    except TypeError:
        raise TypeError(
            "gold_arcs must be an iterable of (head, dependent, label) triples"
        ) from None
    if len(arcs) != n:
        raise ValueError(
            f"expected {n} gold arcs (one head per token), got {len(arcs)}"
        )
    normalised = set()
    heads_seen = {}
    roots = 0
    for i, arc in enumerate(arcs):
        if not isinstance(arc, (tuple, list)) or len(arc) != 3:
            raise ValueError(
                f"gold arc {i} must be a (head, dependent, label) triple, "
                f"got {arc!r}"
            )
        head, dep, label = arc
        if isinstance(head, bool) or not isinstance(head, int):
            raise TypeError(
                f"gold arc {i}: head must be an int, got {head!r}"
            )
        if isinstance(dep, bool) or not isinstance(dep, int):
            raise TypeError(
                f"gold arc {i}: dependent must be an int, got {dep!r}"
            )
        if not isinstance(label, str) or not label:
            raise ValueError(
                f"gold arc {i}: label must be a non-empty string, "
                f"got {label!r}"
            )
        if not 0 <= head <= n:
            raise ValueError(
                f"gold arc {i}: head {head} out of range for {n} tokens "
                "(0 = ROOT, 1..n = tokens)"
            )
        if not 1 <= dep <= n:
            raise ValueError(
                f"gold arc {i}: dependent {dep} out of range for {n} tokens"
            )
        if head == dep:
            raise ValueError(f"gold arc {i}: token {dep} cannot head itself")
        if dep in heads_seen:
            raise ValueError(
                f"token {dep} ({tokens[dep - 1]!r}) already has a head "
                f"({heads_seen[dep]}); each token needs exactly one head"
            )
        heads_seen[dep] = head
        if head == ROOT:
            roots += 1
        normalised.add((head, dep, label))
    missing = [i for i in range(1, n + 1) if i not in heads_seen]
    if missing:
        raise ValueError(
            f"tokens {missing} have no head in the gold arcs; every token "
            "except ROOT needs exactly one head"
        )
    if roots != 1:
        raise ValueError(
            f"expected exactly one root arc (head 0), got {roots}"
        )
    # Cycle check: follow head links; every token must reach ROOT.
    head_of = {dep: head for head, dep, _ in normalised}
    for start in range(1, n + 1):
        seen = set()
        cur = start
        while cur != ROOT:
            if cur in seen:
                raise ValueError(
                    f"gold arcs contain a cycle involving token {cur} "
                    f"({tokens[cur - 1]!r})"
                )
            seen.add(cur)
            cur = head_of[cur]
    return normalised


def is_valid_tree(arcs, n_tokens):
    """Return True iff ``arcs`` form a valid dependency tree over n tokens.

    Valid means: one arc per token (1..n), exactly one root arc (head 0),
    and no cycles (every token reaches ROOT by following head links).
    """
    try:
        arc_list = list(arcs)
    except TypeError:
        return False
    if len(arc_list) != n_tokens:
        return False
    head_of = {}
    roots = 0
    for arc in arc_list:
        try:
            head, dep, _label = arc
        except (TypeError, ValueError):
            return False
        if not isinstance(head, int) or not isinstance(dep, int):
            return False
        if not 0 <= head <= n_tokens or not 1 <= dep <= n_tokens:
            return False
        if head == dep or dep in head_of:
            return False
        head_of[dep] = head
        if head == ROOT:
            roots += 1
    if roots != 1 or len(head_of) != n_tokens:
        return False
    for start in range(1, n_tokens + 1):
        seen = set()
        cur = start
        while cur != ROOT:
            if cur in seen or cur not in head_of:
                return False
            seen.add(cur)
            cur = head_of[cur]
    return True


class Parser:
    """Arc-standard shift-reduce parser configuration.

    ``stack`` starts as ``[ROOT]`` and ``buffer`` holds token indices
    1..n.  ``arcs`` collects ``(head, dependent, label)`` triples.
    """

    def __init__(self, tokens):
        validate_tokens(tokens)
        self.tokens = list(tokens)
        self.n = len(tokens)
        self.stack = [ROOT]
        self.buffer = list(range(1, self.n + 1))
        self.arcs = set()
        self.transitions = []

    # -- transitions -------------------------------------------------
    def shift(self):
        """Move the first buffer token onto the stack."""
        if not self.buffer:
            raise ValueError("SHIFT is impossible: the buffer is empty")
        self.stack.append(self.buffer.pop(0))
        self.transitions.append(Transition(SHIFT))

    def left_arc(self, label):
        """Attach stack[-2] as a dependent of stack[-1]; pop stack[-2]."""
        if len(self.stack) < 2:
            raise ValueError("LEFT-ARC needs at least two items on the stack")
        dep = self.stack[-2]
        if dep == ROOT:
            raise ValueError("LEFT-ARC cannot make ROOT a dependent")
        head = self.stack[-1]
        self._check_label(label)
        self.arcs.add((head, dep, label))
        del self.stack[-2]
        self.transitions.append(Transition(LEFT_ARC, label))

    def right_arc(self, label):
        """Attach stack[-1] as a dependent of stack[-2]; pop stack[-1]."""
        if len(self.stack) < 2:
            raise ValueError("RIGHT-ARC needs at least two items on the stack")
        head = self.stack[-2]
        dep = self.stack[-1]
        self._check_label(label)
        self.arcs.add((head, dep, label))
        self.stack.pop()
        self.transitions.append(Transition(RIGHT_ARC, label))

    def apply(self, transition):
        """Apply a Transition object (or a (name, label) pair)."""
        if isinstance(transition, tuple):
            name, label = transition[0], transition[1] if len(transition) > 1 else None
        else:
            name, label = transition.name, transition.label
        if name == SHIFT:
            self.shift()
        elif name == LEFT_ARC:
            self.left_arc(label)
        elif name == RIGHT_ARC:
            self.right_arc(label)
        else:
            raise ValueError(f"unknown transition {name!r}")

    def is_terminal(self):
        """True when the buffer is empty and only ROOT is on the stack."""
        return not self.buffer and self.stack == [ROOT]

    @staticmethod
    def _check_label(label):
        if not isinstance(label, str) or not label:
            raise ValueError(
                f"arc label must be a non-empty string, got {label!r}"
            )

    def __repr__(self):
        return (
            f"Parser(stack={self.stack}, buffer={self.buffer}, "
            f"arcs={sorted(self.arcs)})"
        )


def oracle_action(parser, gold_arcs):
    """Pick the next correct transition for ``parser`` given gold arcs.

    Standard arc-standard oracle: prefer LEFT-ARC / RIGHT-ARC when the
    top two stack items are linked in the gold tree *and* the dependent
    has no remaining unattached dependents in the buffer; otherwise
    SHIFT.  Returns a ``Transition``.
    """
    gold = {(h, d): label for h, d, label in gold_arcs}
    # A token still has pending gold dependents iff some gold arc has it
    # as head and the dependent is still in the buffer.
    pending = {
        h
        for (h, d) in gold
        if d in parser.buffer
    }
    if len(parser.stack) >= 2:
        s1, s2 = parser.stack[-1], parser.stack[-2]
        # LEFT-ARC: s2's head is s1 (s2 <- s1), s2 fully attached already.
        if (s1, s2) in gold and s2 not in pending:
            return Transition(LEFT_ARC, gold[(s1, s2)])
        # RIGHT-ARC: s1's head is s2 (s2 -> s1), s1 fully attached already.
        if (s2, s1) in gold and s1 not in pending:
            return Transition(RIGHT_ARC, gold[(s2, s1)])
    if not parser.buffer:
        raise ValueError(
            "oracle is stuck: buffer is empty but the parse is not "
            "terminal (gold arcs may not form a projective tree)"
        )
    return Transition(SHIFT)


def parse(tokens, gold_arcs):
    """Parse ``tokens`` with the oracle and gold arcs.

    Returns ``(arcs, transitions)`` where ``arcs`` is a set of
    ``(head, dependent, label)`` triples and ``transitions`` is the list
    of ``Transition`` objects applied.  Raises ValueError/TypeError for
    empty or non-string tokens and for malformed gold arcs.
    """
    gold = validate_gold_arcs(tokens, gold_arcs)
    parser = Parser(tokens)
    limit = 4 * parser.n + 10  # a correct run takes exactly 2n steps
    while not parser.is_terminal():
        if len(parser.transitions) >= limit:
            raise RuntimeError(
                "parse did not terminate; gold arcs may not be projective"
            )
        parser.apply(oracle_action(parser, gold))
    return parser.arcs, parser.transitions


def to_conll(tokens, arcs):
    """Render a parse as CoNLL-style lines: ``id<TAB>token<TAB>head<TAB>deprel``.

    Token ids are 1-based; the root token has head 0 and deprel ``root``.
    """
    validate_tokens(tokens)
    head_of = {}
    label_of = {}
    for head, dep, label in arcs:
        head_of[dep] = head
        label_of[dep] = label
    lines = []
    for i, tok in enumerate(tokens, start=1):
        if i not in head_of:
            raise ValueError(
                f"token {i} ({tok!r}) has no head in the arc set; "
                "pass a complete parse"
            )
        lines.append(f"{i}\t{tok}\t{head_of[i]}\t{label_of[i]}")
    return "\n".join(lines)


# -- built-in example sentences (1-based indices, head 0 = ROOT) -----
# Labels follow Universal Dependencies conventions.
EXAMPLES = {
    "The cat sat on the mat": [
        (0, 3, "root"),    # sat is the root
        (3, 2, "nsubj"),   # cat <- sat
        (2, 1, "det"),     # The <- cat
        (3, 6, "obl"),     # mat <- sat
        (6, 4, "case"),    # on <- mat
        (6, 5, "det"),     # the <- mat
    ],
    "She eats an apple": [
        (0, 2, "root"),    # eats is the root
        (2, 1, "nsubj"),   # She <- eats
        (2, 4, "obj"),     # apple <- eats
        (4, 3, "det"),     # an <- apple
    ],
    "John loves Mary": [
        (0, 2, "root"),    # loves is the root
        (2, 1, "nsubj"),   # John <- loves
        (2, 3, "obj"),     # Mary <- loves
    ],
    "The dog chased the ball quickly": [
        (0, 3, "root"),    # chased is the root
        (3, 2, "nsubj"),   # dog <- chased
        (2, 1, "det"),     # The <- dog
        (3, 5, "obj"),     # ball <- chased
        (5, 4, "det"),     # the <- ball
        (3, 6, "advmod"),  # quickly <- chased
    ],
}


def parse_sentence(sentence):
    """Parse a built-in example sentence by its exact text.

    Returns ``(tokens, arcs, transitions)``.  Raises ValueError for an
    unknown sentence -- only the sentences in ``EXAMPLES`` carry gold
    arcs, so there is nothing to parse an unseen sentence against.
    """
    if not isinstance(sentence, str):
        raise TypeError(
            f"sentence must be a string, got {type(sentence).__name__}"
        )
    if sentence not in EXAMPLES:
        known = ", ".join(repr(s) for s in EXAMPLES)
        raise ValueError(
            f"unknown sentence {sentence!r}: no gold arcs available. "
            f"Known example sentences: {known}"
        )
    tokens = sentence.split()
    arcs, transitions = parse(tokens, EXAMPLES[sentence])
    return tokens, arcs, transitions
