"""2-D Walsh-Hadamard transform (FWHT) and coefficient truncation.

The Walsh-Hadamard transform is the +/-1 cousin of the DFT/DCT: its
basis functions are square waves (sequency-ordered Walsh functions),
so it needs only additions and subtractions -- no multiplications --
which is why it shows up in fast codecs and compressed sensing.

Convention: the transform is orthonormal. With ``H_n`` the Sylvester
Hadamard matrix of order ``n`` scaled by ``1/sqrt(n)``::

    coeffs = H_m @ image @ H_n.T        (image shape (m, n))

Both dimensions must be powers of two. Because the matrix is
symmetric and orthogonal, the inverse is the same operation, and
energy is preserved exactly (Parseval): ``sum(coeffs**2)`` equals
``sum(image**2)``. For smooth images most energy compacts into a few
low-sequency coefficients, so keeping only the largest-magnitude
fraction and inverting gives a recognisable reconstruction -- the
demo and :func:`energy_fraction` quantify that compaction.
"""

import numpy as np


def _is_power_of_two(n):
    return n >= 1 and (n & (n - 1)) == 0


def _validate_order(order):
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError(
            f"order must be a power-of-two integer >= 1, got {order!r}")
    order = int(order)
    if not _is_power_of_two(order):
        raise ValueError(
            f"order must be a power of two, got {order}")
    return order


def _validate_image(image, name="image"):
    """Return ``image`` as float64 2-D with power-of-two sides."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be a 2-D array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    for side in arr.shape:
        if not _is_power_of_two(side):
            raise ValueError(
                f"{name} dimensions must be powers of two, "
                f"got shape {arr.shape}")
    return arr


def _validate_fraction(keep_fraction):
    if isinstance(keep_fraction, bool) or not isinstance(
            keep_fraction, (int, float, np.integer, np.floating)):
        raise ValueError(
            "keep_fraction must be a number in (0, 1], got "
            f"{keep_fraction!r}")
    keep_fraction = float(keep_fraction)
    if not np.isfinite(keep_fraction) or not 0.0 < keep_fraction <= 1.0:
        raise ValueError(
            f"keep_fraction must lie in (0, 1], got {keep_fraction}")
    return keep_fraction


def hadamard_matrix(order):
    """Return the orthonormal Sylvester Hadamard matrix of ``order``.

    Entries are ``+1/sqrt(order)`` or ``-1/sqrt(order)``; the matrix is
    symmetric and orthogonal (``H @ H.T == I``). ``order`` must be a
    power of two.
    """
    order = _validate_order(order)
    matrix = np.array([[1.0]])
    while matrix.shape[0] < order:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix / np.sqrt(order)


def fwht_1d(signal):
    """Fast Walsh-Hadamard transform of a 1-D power-of-two signal.

    Iterative butterfly: O(n log n) additions/subtractions, scaled by
    ``1/sqrt(n)`` so the transform is orthonormal and self-inverse.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"signal must be a 1-D array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("signal must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError("signal must contain only finite values")
    if not _is_power_of_two(arr.size):
        raise ValueError(
            f"signal length must be a power of two, got {arr.size}")

    out = arr.copy()
    step = 1
    while step < out.size:
        blocks = out.reshape(-1, 2 * step)
        left = blocks[:, :step].copy()
        right = blocks[:, step:].copy()
        blocks[:, :step] = left + right
        blocks[:, step:] = left - right
        step *= 2
    return out / np.sqrt(out.size)


def wht2(image):
    """Forward 2-D Walsh-Hadamard transform of ``image``.

    ``image`` is a 2-D array whose sides are powers of two (rectangles
    are fine). Returns float64 coefficients of the same shape; the
    input is never modified.
    """
    arr = _validate_image(image)
    rows_done = np.stack([fwht_1d(row) for row in arr])
    return np.stack([fwht_1d(col) for col in rows_done.T]).T


def iwht2(coeffs):
    """Inverse 2-D Walsh-Hadamard transform.

    The orthonormal transform is its own inverse, so this applies the
    same butterflies; ``iwht2(wht2(image))`` reproduces ``image``.
    """
    arr = _validate_image(coeffs, name="coeffs")
    return wht2(arr)


def truncate_coefficients(coeffs, keep_fraction):
    """Keep only the largest-magnitude ``keep_fraction`` of coefficients.

    The rest are set to zero. At least one coefficient (the largest)
    is always kept. Returns a new array; the input is not modified.
    """
    arr = _validate_image(coeffs, name="coeffs")
    keep_fraction = _validate_fraction(keep_fraction)

    keep = max(1, int(np.ceil(keep_fraction * arr.size)))
    if keep >= arr.size:
        return arr.copy()
    magnitudes = np.abs(arr).ravel()
    # Threshold = keep-th largest magnitude; ties may keep a few extra,
    # so select exact indices instead to honour the count.
    keep_idx = np.argpartition(magnitudes, arr.size - keep)[-keep:]
    truncated = np.zeros_like(arr)
    truncated.flat[keep_idx] = arr.flat[keep_idx]
    return truncated


def energy_fraction(coeffs, keep_fraction):
    """Fraction of total energy held by the largest coefficients.

    Returns a float in [0, 1]: the energy (sum of squares) of the
    largest-magnitude ``keep_fraction`` of coefficients divided by the
    total energy. A zero array has no energy and returns 0.0.
    """
    arr = _validate_image(coeffs, name="coeffs")
    keep_fraction = _validate_fraction(keep_fraction)

    total = float(np.sum(arr ** 2))
    if total == 0.0:
        return 0.0
    truncated = truncate_coefficients(arr, keep_fraction)
    return float(np.sum(truncated ** 2) / total)


def reconstruct_with_fraction(image, keep_fraction):
    """Transform, truncate to ``keep_fraction``, and invert.

    Returns the reconstructed float64 image (same shape as the input).
    ``keep_fraction=1`` reproduces the input exactly (to float error);
    smaller fractions trade detail for a sparser coefficient set.
    """
    arr = _validate_image(image)
    keep_fraction = _validate_fraction(keep_fraction)
    return iwht2(truncate_coefficients(wht2(arr), keep_fraction))


def psnr(reference, image, peak=255.0):
    """Peak signal-to-noise ratio in dB between two same-shape arrays.

    Returns ``float('inf')`` for identical inputs.
    """
    ref = np.asarray(reference, dtype=np.float64)
    img = np.asarray(image, dtype=np.float64)
    if ref.shape != img.shape:
        raise ValueError(
            f"shape mismatch: reference {ref.shape} vs image {img.shape}")
    if ref.size == 0:
        raise ValueError("arrays must not be empty")
    if not (np.isfinite(ref).all() and np.isfinite(img).all()):
        raise ValueError("arrays must contain only finite values")
    mse = float(np.mean((ref - img) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10(peak ** 2 / mse)
