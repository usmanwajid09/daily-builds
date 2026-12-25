"""Demo: A* around a wall, 4- vs 8-directional, and a sealed goal."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from a_star_search.a_star_search import a_star, grid_from_strings

MAP = [
    "........",
    ".####...",
    "....#.#.",
    ".##.#.#.",
    "...#....",
    ".####.#.",
    "........",
]


def show(grid, path, start, goal):
    marks = [list("." if cell == 0 else "#" for cell in row) for row in grid]
    for r, c in path or []:
        marks[r][c] = "*"
    marks[start[0]][start[1]] = "S"
    marks[goal[0]][goal[1]] = "G"
    print("\n".join("".join(row) for row in marks))


def main():
    grid = grid_from_strings(MAP)
    start, goal = (0, 0), (6, 7)
    path, cost = a_star(grid, start, goal)
    print(f"4-directional: cost {cost:.2f}, {len(path)} cells")
    show(grid, path, start, goal)
    path, cost = a_star(grid, start, goal, diagonal=True)
    print(f"\n8-directional: cost {cost:.2f}, {len(path)} cells")
    show(grid, path, start, goal)

    sealed = grid_from_strings(["...", "###", "..."])
    path, cost = a_star(sealed, (0, 0), (2, 2))
    print(f"\nsealed goal: path={path}, cost={cost}")


if __name__ == "__main__":
    main()
