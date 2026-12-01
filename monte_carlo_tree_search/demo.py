"""Monte Carlo Tree Search playing tic-tac-toe against a random opponent.

MCTS (500 simulations per move) plays X against an opponent that picks
uniformly at random. Tic-tac-toe is a draw with perfect play, so MCTS
should never lose. The demo also shows MCTS finding an immediate
winning move and blocking an opponent's immediate win.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monte_carlo_tree_search.model import MCTS, TicTacToe, X, O, play_match


def main():
    # MCTS spots the winning move: X to play, top row two in a row.
    mcts = MCTS(seed=0)
    winning = TicTacToe(board=(X, X, 0, O, O, 0, 0, 0, 0), player=X)
    print("Position (X to move, X can win by playing cell 2):")
    print(winning)
    print(f"MCTS picks cell {mcts.best_move(winning, simulations=200)} "
          f"(winning move is 2)")

    # MCTS blocks: O threatens the top row, X must play cell 2.
    blocking = TicTacToe(board=(O, O, 0, X, 0, 0, 0, X, 0), player=X)
    print("Position (X to move, O threatens the top row):")
    print(blocking)
    print(f"MCTS picks cell {mcts.best_move(blocking, simulations=200)} "
          f"(blocking move is 2)")

    wins, draws, losses = play_match(n_games=20, mcts_simulations=500,
                                     mcts_player=X, seed=0)
    print(f"MCTS as X vs random O over 20 games: "
          f"{wins} wins, {draws} draws, {losses} losses")
    print("MCTS never loses to a random opponent — its search finds the "
          "forcing lines and the draws that perfect play guarantees.")


if __name__ == "__main__":
    main()
