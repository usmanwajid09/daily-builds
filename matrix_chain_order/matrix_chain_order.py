"""Matrix-chain multiplication order by dynamic programming.

Multiplying matrices is associative, so ``A x B x C`` gives the same
result however it is parenthesised -- but the number of scalar
multiplications can differ by orders of magnitude.  Given the
dimension list ``dims`` where matrix ``i`` is ``dims[i] x dims[i+1]``,
this finds the parenthesisation with the fewest scalar
multiplications: DP over chain lengths, ``cost[i][j]`` = cheapest
way to multiply matrices ``i..j``, trying every last split point
``k`` (cost ``dims[i] * dims[k+1] * dims[j+1]`` for the final
multiply).  Matrices are named A, B, C, ... (A1, A2, ... past Z).
"""

__all__ = ["matrix_chain_order", "optimal_parenthesization"]


def _validate(dims):
    if dims is None or isinstance(dims, (str, bytes)):
        raise ValueError("dims must be an iterable of positive ints")
    try:
        values = list(dims)
    except TypeError:
        raise ValueError("dims must be an iterable of positive ints") from None
    if len(values) < 2:
        raise ValueError(
            f"dims needs at least 2 entries (one matrix), got {len(values)}")
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"dims[{i}] must be an int, got {value!r}")
        if value <= 0:
            raise ValueError(f"dims[{i}] must be > 0, got {value}")
    return values


def _name(i):
    return chr(ord("A") + i) if i < 26 else f"A{i + 1}"


def _solve(dims):
    """Return (cost_table, split_table) for matrices 0..n-1."""
    n = len(dims) - 1
    cost = [[0] * n for _ in range(n)]
    split = [[-1] * n for _ in range(n)]
    for length in range(2, n + 1):            # chain length
        for i in range(n - length + 1):
            j = i + length - 1
            best, best_k = None, -1
            for k in range(i, j):             # last split after k
                candidate = (cost[i][k] + cost[k + 1][j]
                             + dims[i] * dims[k + 1] * dims[j + 1])
                if best is None or candidate < best:
                    best, best_k = candidate, k
            cost[i][j], split[i][j] = best, best_k
    return cost, split


def _render(split, i, j):
    if i == j:
        return _name(i)
    k = split[i][j]
    return f"({_render(split, i, k)}{_render(split, k + 1, j)})"


def matrix_chain_order(dims):
    """Return ``(min_multiplications, parenthesization)``.

    Example: ``matrix_chain_order([10, 30, 5, 60])`` multiplies
    A(10x30) B(30x5) C(5x60); ``((AB)C)`` costs 4500 scalar
    multiplications vs 27000 for ``(A(BC))``.
    """
    values = _validate(dims)
    cost, split = _solve(values)
    n = len(values) - 1
    return cost[0][n - 1], _render(split, 0, n - 1)


def optimal_parenthesization(dims):
    """Return only the optimal parenthesization string, e.g. '((AB)C)'."""
    return matrix_chain_order(dims)[1]
