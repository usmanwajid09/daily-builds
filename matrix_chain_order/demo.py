"""Demo: cheapest order to multiply a chain of matrices (DP)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from matrix_chain_order.matrix_chain_order import matrix_chain_order


def main():
    # A 10x30, B 30x5, C 5x60: ((AB)C)=4500 vs (A(BC))=27000.
    dims = [10, 30, 5, 60]
    cost, parens = matrix_chain_order(dims)
    print(f"dims {dims}: optimal {parens} = {cost} scalar multiplications")

    # Classic CLRS chain of six matrices.
    dims = [30, 35, 15, 5, 10, 20, 25]
    cost, parens = matrix_chain_order(dims)
    print(f"dims {dims}: optimal {parens} = {cost} scalar multiplications")

    dims = [5, 10, 3, 12, 5, 50, 6]
    cost, parens = matrix_chain_order(dims)
    print(f"dims {dims}: optimal {parens} = {cost} scalar multiplications")


if __name__ == "__main__":
    main()
