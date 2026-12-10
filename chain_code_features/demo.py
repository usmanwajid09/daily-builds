"""Demo: chain code, shape number and perimeter of a square boundary."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chain_code_features.chain_code import (
    chain_code,
    direction_histogram,
    first_difference,
    perimeter,
    shape_number,
)


def square_boundary(side=4, start=(2, 2)):
    """Ordered (row, col) pixels around a square, clockwise."""
    r, c = start
    points = ([(r, c + i) for i in range(side)]
              + [(r + i, c + side) for i in range(side)]
              + [(r + side, c + side - i) for i in range(side)]
              + [(r + side - i, c) for i in range(side)])
    return points


def main():
    points = square_boundary()
    codes = chain_code(points, closed=True)
    print(f"square boundary: {len(points)} points, side 4")
    print(f"chain code: {codes.tolist()}")
    print(f"first difference: {first_difference(codes, closed=True).tolist()}")
    print(f"shape number: {shape_number(codes)}")
    print(f"perimeter estimate: {perimeter(codes):.3f} (exact 16)")
    print(f"direction histogram: {direction_histogram(codes).astype(int).tolist()}")
    return codes


if __name__ == "__main__":
    main()
