# cky_parser

CKY chart parser for grammars in Chomsky Normal Form: recognition,
full parse-tree enumeration, and DP parse counting without
enumeration. Stdlib only.

## Usage

```python
from cky_parser.cky import CKYParser, EXAMPLE_GRAMMAR, format_tree

parser = CKYParser(EXAMPLE_GRAMMAR, start="S")
parser.recognize("the dog saw the cat")        # True
parser.count_parses("the dog saw the cat in the park")  # 2 (PP attachment)
trees = parser.parse("the dog saw the cat")
print(format_tree(trees[0]))
# (S (NP (Det the) (N dog)) (VP (V saw) (NP (Det the) (N cat))))
```

Grammar format: `{nonterminal: [rhs, ...]}` where each rhs is one
terminal string or a pair of nonterminals. Non-CNF productions
(unary nonterminal rules, longer rhs, unknown symbols), an unknown
start symbol, and empty sentences raise `ValueError`.
`parse(..., max_parses=N)` caps enumeration.

## Demo

```bash
python cky_parser/demo.py
```

## Tests

```bash
python -m pytest tests/test_cky_parser.py -q
```
