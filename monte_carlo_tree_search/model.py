"""Monte Carlo Tree Search (UCT) playing tic-tac-toe.

MCTS builds a search tree by repeating four steps:

1. Selection — descend from the root, always picking the child with the
   highest UCT score ``Q + c * sqrt(ln(N_parent) / N_child)``, until a
   node that is not fully expanded (or terminal) is reached.
2. Expansion — add one untried move as a new child node.
3. Simulation (rollout) — play random moves from the new node to the
   end of the game.
4. Backpropagation — update visit counts and win totals along the path
   back to the root.

With enough simulations per move, MCTS plays tic-tac-toe perfectly:
against a random opponent it should never lose (wins and draws only),
and it finds an immediate winning move or a necessary block when one
exists.
"""

import numpy as np

# Board cells: 0 = empty, 1 = X, -1 = O. X always moves first.
EMPTY, X, O = 0, 1, -1
_LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
          (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
          (0, 4, 8), (2, 4, 6))              # diagonals


class TicTacToe:
    """Immutable tic-tac-toe state: board tuple + player to move."""

    def __init__(self, board=None, player=X):
        if board is None:
            board = (EMPTY,) * 9
        board = tuple(board)
        if len(board) != 9:
            raise ValueError("board must have exactly 9 cells")
        if any(cell not in (EMPTY, X, O) for cell in board):
            raise ValueError("board cells must be 0 (empty), 1 (X) or -1 (O)")
        if player not in (X, O):
            raise ValueError("player must be 1 (X) or -1 (O)")
        n_x = board.count(X)
        n_o = board.count(O)
        if not (n_x == n_o or n_x == n_o + 1):
            raise ValueError("invalid board: X must have played as many "
                             "moves as O, or exactly one more")
        self.board = board
        self.player = player

    def winner(self):
        """1 if X won, -1 if O won, 0 if no winner yet."""
        for a, b, c in _LINES:
            if (self.board[a] != EMPTY
                    and self.board[a] == self.board[b] == self.board[c]):
                return self.board[a]
        return 0

    def is_terminal(self):
        return self.winner() != 0 or EMPTY not in self.board

    def is_draw(self):
        return self.winner() == 0 and EMPTY not in self.board

    def legal_moves(self):
        """Indices of empty cells."""
        return [i for i, cell in enumerate(self.board) if cell == EMPTY]

    def move(self, cell):
        """State after the current player marks ``cell``."""
        if not isinstance(cell, (int, np.integer)) or not 0 <= cell <= 8:
            raise ValueError("cell must be an int in 0..8")
        if self.is_terminal():
            raise ValueError("cannot move: the game is already over")
        if self.board[cell] != EMPTY:
            raise ValueError(f"cell {cell} is already occupied")
        board = list(self.board)
        board[cell] = self.player
        return TicTacToe(tuple(board), player=-self.player)

    def __repr__(self):
        symbols = {EMPTY: ".", X: "X", O: "O"}
        rows = [" ".join(symbols[self.board[r * 3 + c]] for c in range(3))
                for r in range(3)]
        return "\n".join(rows)


class MCTSNode:
    """One node of the search tree."""

    def __init__(self, state, parent=None, move=None):
        self.state = state
        self.parent = parent
        self.move = move  # move from parent state to this state (None at root)
        self.children = {}
        self.visits = 0
        # Total reward from the perspective of the player who made the
        # move leading to this node (the parent's player).
        self.value = 0.0
        self._untried = state.legal_moves()

    @property
    def fully_expanded(self):
        return len(self._untried) == 0

    def uct_child(self, exploration=1.41):
        """Child with the highest UCT score (ties broken by insertion order)."""
        best, best_score = None, float("-inf")
        for child in self.children.values():
            if child.visits == 0:
                return child  # unvisited children first
            exploit = child.value / child.visits
            explore = exploration * np.sqrt(np.log(self.visits) / child.visits)
            score = exploit + explore
            if score > best_score:
                best, best_score = child, score
        return best

    def expand(self):
        """Add a child for one untried move and return it."""
        if self.fully_expanded:
            raise RuntimeError("cannot expand a fully expanded node")
        move = self._untried.pop()
        child = MCTSNode(self.state.move(move), parent=self, move=move)
        self.children[move] = child
        return child


class MCTS:
    """UCT Monte Carlo Tree Search for tic-tac-toe."""

    def __init__(self, exploration=1.41, seed=None):
        if exploration < 0:
            raise ValueError("exploration must be non-negative")
        self.exploration = float(exploration)
        self.rng = np.random.default_rng(seed)

    def _rollout(self, state):
        """Random playout from ``state``. Returns +1 (X wins), -1, or 0."""
        while not state.is_terminal():
            moves = state.legal_moves()
            state = state.move(int(self.rng.choice(moves)))
        return state.winner()

    def _backpropagate(self, node, result):
        """Update visits/value up to the root.

        ``result`` is +1 if X won, -1 if O won, 0 for a draw. A node's
        value is kept from the perspective of the player who moved into
        it, i.e. the opponent of the player to move at that node.
        """
        while node is not None:
            node.visits += 1
            incoming_player = -node.state.player  # player who moved here
            node.value += result if incoming_player == X else -result
            node = node.parent

    def search(self, state, simulations):
        """Run ``simulations`` MCTS iterations from ``state``; return the root."""
        if not isinstance(simulations, int) or simulations <= 0:
            raise ValueError("simulations must be a positive integer")
        root = MCTSNode(state)
        for _ in range(simulations):
            node = root
            while not node.state.is_terminal() and node.fully_expanded:
                node = node.uct_child(self.exploration)
            if not node.state.is_terminal():
                node = node.expand()
            result = self._rollout(node.state)
            self._backpropagate(node, result)
        return root

    def best_move(self, state, simulations):
        """Most-visited move from ``state`` after ``simulations`` iterations."""
        if state.is_terminal():
            raise ValueError("cannot choose a move from a terminal state")
        root = self.search(state, simulations)
        move = max(root.children.values(), key=lambda child: child.visits).move
        return move


def play_game(mcts_simulations=500, mcts_player=X, seed=None, exploration=1.41):
    """One game: MCTS (``mcts_player``) vs a uniformly random opponent.

    Returns +1 if X won, -1 if O won, 0 for a draw.
    """
    rng = np.random.default_rng(seed)
    mcts = MCTS(exploration=exploration, seed=seed)
    state = TicTacToe()
    while not state.is_terminal():
        if state.player == mcts_player:
            move = mcts.best_move(state, mcts_simulations)
        else:
            move = int(rng.choice(state.legal_moves()))
        state = state.move(move)
    return state.winner()


def play_match(n_games=20, mcts_simulations=500, mcts_player=X, seed=None):
    """``n_games`` MCTS-vs-random games. Returns (wins, draws, losses) for MCTS."""
    if not isinstance(n_games, int) or n_games <= 0:
        raise ValueError("n_games must be a positive integer")
    wins = draws = losses = 0
    for i in range(n_games):
        result = play_game(mcts_simulations=mcts_simulations,
                           mcts_player=mcts_player, seed=None if seed is None else seed + i)
        if result == mcts_player:
            wins += 1
        elif result == 0:
            draws += 1
        else:
            losses += 1
    return wins, draws, losses
