# Shift-Reduce Dependency Parser

A dependency parser built from scratch (stdlib only) using the
**arc-standard** transition system: a stack, a buffer, and a set of
arcs, driven by three transitions — `SHIFT`, `LEFT-ARC(label)` and
`RIGHT-ARC(label)`. A small oracle picks the next correct transition
from a gold tree, so `parse()` performs oracle-guided parsing of a
token list against its gold arcs.

## How it works

- **Configuration:** `stack = [ROOT]`, `buffer = [1..n]`, `arcs = {}`.
  - `SHIFT` moves the first buffer token onto the stack.
  - `LEFT-ARC(label)` attaches `stack[-2]` as a dependent of
    `stack[-1]` (arc `stack[-1] -> stack[-2]`) and pops `stack[-2]`.
  - `RIGHT-ARC(label)` attaches `stack[-1]` as a dependent of
    `stack[-2]` (arc `stack[-2] -> stack[-1]`) and pops `stack[-1]`.
- **Oracle:** prefers a LEFT-ARC / RIGHT-ARC when the top two stack
  items are linked in the gold tree *and* the dependent has no
  remaining unattached dependents in the buffer; otherwise SHIFT.
- **Termination:** buffer empty and only `ROOT` on the stack. A
  correct parse takes exactly `2n` transitions for `n` tokens
  (`n` SHIFTs plus `n` arcs, counting the root arc).
- **Output:** CoNLL-style lines `id<TAB>token<TAB>head<TAB>deprel`
  (1-based ids, head `0` = ROOT), via `to_conll()`.
- **Validation:** empty/non-string tokens, unknown sentences, and
  malformed gold arcs (wrong count, duplicate head, out-of-range
  index, multiple roots, cycles) raise `ValueError`/`TypeError`.
  `is_valid_tree(arcs, n)` checks a parse is a single-rooted tree
  where every token has exactly one head.

## Built-in examples

Four sentences with gold arcs (Universal Dependencies labels):

- "The cat sat on the mat"
- "She eats an apple"
- "John loves Mary"
- "The dog chased the ball quickly"

## Run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m dependency_parser.demo
~/workspace/db-venv/bin/python -m pytest tests/test_dependency_parser.py -v
```

Or run the demo from any directory:

```bash
~/workspace/db-venv/bin/python ~/workspace/daily-builds/dependency_parser/demo.py
```

## Example output

```
Sentence: The cat sat on the mat
Transitions used: 12 (expected 12 for 6 tokens)
Valid tree: True
1	The	2	det
2	cat	3	nsubj
3	sat	0	root
4	on	6	case
5	the	6	det
6	mat	3	obl
```

```
Sentence: She eats an apple
Transitions used: 8 (expected 8 for 4 tokens)
Valid tree: True
1	She	2	nsubj
2	eats	0	root
3	an	4	det
4	apple	2	obj
```
