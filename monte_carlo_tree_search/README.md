# monte_carlo_tree_search

Monte Carlo Tree Search (UCT) playing tic-tac-toe. MCTS builds a search
tree by repeating four steps: selection (descend by highest UCT score),
expansion (add one untried move), simulation (random playout to the end
of the game), and backpropagation (update visit counts and win totals
up to the root). With enough simulations per move it plays perfectly:
against a random opponent it never loses.

- `TicTacToe` — immutable board state (tuple of 9 cells: 0 empty, 1 X,
  −1 O) with `winner()`, `is_terminal()`, `is_draw()`, `legal_moves()`,
  and `move(cell)`.
- `MCTSNode` — one tree node: visit count, win total (from the
  perspective of the player who moved into it), UCT child selection,
  expansion.
- `MCTS` — `search(state, simulations)` runs the four-step loop;
  `best_move(state, simulations)` returns the most-visited move.
- `play_game()` / `play_match()` — MCTS vs a uniformly random opponent,
  one game or a match of N games.

## Run

```bash
python monte_carlo_tree_search/demo.py
```

## Demo output

MCTS (500 simulations per move) plays X against a random O:

```text
Position (X to move, X can win by playing cell 2):
X X .
O O .
. . .
MCTS picks cell 2 (winning move is 2)
Position (X to move, O threatens the top row):
O O .
X . .
. X .
MCTS picks cell 2 (blocking move is 2)
MCTS as X vs random O over 20 games: 20 wins, 0 draws, 0 losses
MCTS never loses to a random opponent — its search finds the forcing lines and the draws that perfect play guarantees.
```

MCTS finds the immediate winning move, blocks the opponent's immediate
win, and wins all 20 games against a random opponent.

## Tests

```bash
python -m pytest tests/test_monte_carlo_tree_search.py -v
```
