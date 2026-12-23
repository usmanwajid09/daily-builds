# n_queens_solver

N-Queens backtracking solver: count all solutions (bitmask
recursion), find the first solution or all solutions up to a limit,
validate a board, and render it as text. A solution is a list where
`board[row]` is that row's queen column. Standard library only.

## Usage

```python
from n_queens_solver.n_queens_solver import (
    count_solutions, find_first, find_all, render_board)

count_solutions(8)      # 92
find_first(4)           # [1, 3, 0, 2]
len(find_all(6))        # 4
print(render_board(find_first(4)))
# . Q . .
# . . . Q
# Q . . .
# . . Q .
```

`n` must be an integer from 1 to 15; anything else raises
`ValueError`. n=2 and n=3 have no solutions (`find_first` returns
`None`, `count_solutions` returns 0).

## Demo

```bash
python n_queens_solver/demo.py
```

## Tests

```bash
python -m pytest tests/test_n_queens_solver.py -q
```
