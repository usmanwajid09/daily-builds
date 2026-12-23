"""Demo: solution counts and one rendered 8x8 board."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from n_queens_solver.n_queens_solver import (
    count_solutions,
    find_first,
    is_valid_solution,
    render_board,
)


def main():
    for n in range(1, 11):
        print(f"n={n:2d}: {count_solutions(n):5d} solutions")
    board = find_first(8)
    print(f"\nfirst 8-queens solution (columns per row): {board}")
    print(f"valid: {is_valid_solution(board)}\n")
    print(render_board(board))


if __name__ == "__main__":
    main()
