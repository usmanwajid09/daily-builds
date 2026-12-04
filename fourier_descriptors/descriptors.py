"""Shape description via Fourier descriptors.

A closed contour is treated as a complex signal ``z(t) = x(t) + i*y(t)``
sampled at ``N`` points around the shape. Its discrete Fourier transform
gives the Fourier descriptors: low frequencies describe the overall
shape, high frequencies the fine detail. Truncating the descriptors and
inverting the transform smooths (and compresses) the shape, while
normalised descriptors give a compact, translation/scale/rotation
invariant signature that can be compared with a Euclidean distance for
shape matching.

Only numpy is used — no OpenCV, no PIL, no scipy.
"""

import numpy as np

__all__ = [
    "contour_to_complex",
    "fourier_descriptors",
    "truncate_descriptors",
    "reconstruct_shape",
    "resample_contour",
    "normalise_descriptors",
    "descriptor_distance",
    "match_shape",
]


def _validate_contour(contour):
    """Return ``contour`` as a float ``(N, 2)`` array, or raise ValueError."""
    try:
        arr = np.asarray(contour, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "contour must be an array-like of (x, y) points, got "
            f"{type(contour).__name__}"
        ) from None
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"contour must have shape (N, 2), got shape {arr.shape}"
        )
    if arr.shape[0] < 4:
        raise ValueError(
            f"contour needs at least 4 points, got {arr.shape[0]}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("contour must contain only finite coordinates")
    return arr


def _validate_descriptors(descriptors):
    """Return ``descriptors`` as a 1D complex array, or raise ValueError."""
    try:
        arr = np.asarray(descriptors, dtype=complex)
    except (TypeError, ValueError):
        raise ValueError(
            "descriptors must be an array-like of complex numbers, got "
            f"{type(descriptors).__name__}"
        ) from None
    if arr.ndim != 1:
        raise ValueError(
            f"descriptors must be a 1D array, got shape {arr.shape}"
        )
    if arr.size < 1:
        raise ValueError("descriptors must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("descriptors must contain only finite values")
    return arr


def _validate_n_keep(n_keep, n_points):
    """Validate a truncation count against a descriptor length."""
    if isinstance(n_keep, bool) or not isinstance(n_keep, (int, np.integer)):
        raise ValueError(f"n_keep must be an integer, got {n_keep!r}")
    n_keep = int(n_keep)
    if n_keep < 1 or n_keep > n_points:
        raise ValueError(
            f"n_keep must be between 1 and {n_points}, got {n_keep}"
        )
    return n_keep


def contour_to_complex(contour):
    """Convert an ``(N, 2)`` contour of ``(x, y)`` points to complex numbers.

    Returns ``x + 1j * y`` as a complex array of length ``N``.
    """
    arr = _validate_contour(contour)
    return arr[:, 0] + 1j * arr[:, 1]


def fourier_descriptors(contour):
    """Return the Fourier descriptors of a contour (its DFT).

    The contour is read as the complex sequence ``x + 1j*y`` and
    ``np.fft.fft`` is applied. ``descriptors[0]`` (DC) is ``N`` times
    the centroid, ``descriptors[1]`` carries the overall size and
    orientation, and higher indices carry progressively finer detail.
    """
    return np.fft.fft(contour_to_complex(contour))


def truncate_descriptors(descriptors, n_keep):
    """Keep only ``n_keep`` descriptors, zeroing the rest.

    Keeps the DC term plus the lowest frequencies, split symmetrically
    between the positive frequencies (indices ``1, 2, ...``) and the
    negative frequencies (indices ``N-1, N-2, ...``), so the truncated
    spectrum still describes a real closed curve. ``n_keep == 1`` keeps
    only the centroid; ``n_keep == N`` returns a copy unchanged.
    """
    desc = _validate_descriptors(descriptors)
    n = desc.size
    n_keep = _validate_n_keep(n_keep, n)
    if n_keep == n:
        return desc.copy()
    others = n_keep - 1
    n_pos = (others + 1) // 2
    n_neg = others - n_pos
    out = np.zeros_like(desc)
    out[0] = desc[0]
    if n_pos:
        out[1:1 + n_pos] = desc[1:1 + n_pos]
    if n_neg:
        out[n - n_neg:] = desc[n - n_neg:]
    return out


def resample_contour(contour, n_points):
    """Resample a closed contour to ``n_points`` evenly spaced points.

    Points are placed by arc-length interpolation along the closed
    contour (the last point connects back to the first), so contours of
    different lengths can be compared point-for-point afterwards.
    """
    arr = _validate_contour(contour)
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
        raise ValueError(f"n_points must be an integer, got {n_points!r}")
    n_points = int(n_points)
    if n_points < 4:
        raise ValueError(f"n_points must be at least 4, got {n_points}")
    closed = arr if np.allclose(arr[-1], arr[0]) else np.vstack([arr, arr[:1]])
    steps = np.diff(closed, axis=0)
    lengths = np.hypot(steps[:, 0], steps[:, 1])
    if np.any(lengths == 0):
        raise ValueError(
            "contour must not contain duplicate consecutive points"
        )
    total = lengths.sum()
    if total == 0:
        raise ValueError("contour has zero perimeter")
    cumdist = np.concatenate([[0.0], np.cumsum(lengths)])
    targets = np.linspace(0.0, total, n_points, endpoint=False)
    x = np.interp(targets, cumdist, closed[:, 0])
    y = np.interp(targets, cumdist, closed[:, 1])
    return np.column_stack([x, y])


def reconstruct_shape(descriptors, n_points=None):
    """Reconstruct a contour from its Fourier descriptors.

    Applies ``np.fft.ifft`` and returns the points as an ``(N, 2)``
    float array. If ``n_points`` is given and differs from the
    descriptor count, the spectrum is resampled in the frequency
    domain (low frequencies copied, scaled to preserve size) so the
    reconstruction has exactly ``n_points`` points.
    """
    desc = _validate_descriptors(descriptors)
    n = desc.size
    if n_points is None:
        return np.column_stack([np.fft.ifft(desc).real,
                                np.fft.ifft(desc).imag])
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
        raise ValueError(f"n_points must be an integer, got {n_points!r}")
    n_points = int(n_points)
    if n_points < 4:
        raise ValueError(f"n_points must be at least 4, got {n_points}")
    if n_points == n:
        return np.column_stack([np.fft.ifft(desc).real,
                                np.fft.ifft(desc).imag])
    # Spectral resampling: copy the lowest frequencies into a spectrum
    # of the new length, scaled so the shape keeps its size
    # (ifft divides by the new length, fft divided by the old one).
    out = np.zeros(n_points, dtype=complex)
    scale = n_points / n
    out[0] = desc[0] * scale
    n_pos = (n - 1) // 2 if n % 2 else n // 2 - 1
    m_pos = (n_points - 1) // 2 if n_points % 2 else n_points // 2 - 1
    k_pos = min(n_pos, m_pos)
    if k_pos > 0:
        out[1:1 + k_pos] = desc[1:1 + k_pos] * scale
    n_neg = n_pos
    m_neg = m_pos
    k_neg = min(n_neg, m_neg)
    if k_neg > 0:
        out[n_points - k_neg:] = desc[n - k_neg:] * scale
    recon = np.fft.ifft(out)
    return np.column_stack([recon.real, recon.imag])


def normalise_descriptors(descriptors):
    """Normalise descriptors for translation, scale, rotation and start point.

    What is done, in order:

    1. **Translation invariance** — the DC term (``F[0]``) is set to
       zero, removing the centroid.
    2. **Scale invariance** — every coefficient is divided by ``|F1|``,
       so a shape and a scaled copy have identical descriptors.
    3. **Rotation and start-point invariance** — each coefficient
       ``F[k]`` is multiplied by ``exp(-i * k * arg(F1))``. Rotating the
       shape multiplies every ``F[k]`` by the same phase, and shifting
       the start point multiplies ``F[k]`` by ``exp(-2*pi*i*k*m/N)``;
       both effects cancel against the ``F1`` reference, leaving
       ``F1 == 1`` (real) and the remaining phases relative to it.

    Raises ``ValueError`` if ``|F1|`` is zero (a degenerate contour
    with no first harmonic, e.g. a single point repeated).
    """
    desc = _validate_descriptors(descriptors)
    if desc.size < 2:
        raise ValueError(
            "normalisation needs at least 2 descriptors, "
            f"got {desc.size}"
        )
    f1 = desc[1]
    magnitude = abs(f1)
    if magnitude == 0:
        raise ValueError(
            "cannot normalise descriptors: |F1| is zero, the contour "
            "has no first harmonic (degenerate shape)"
        )
    out = desc.astype(complex).copy()
    out[0] = 0.0
    out /= magnitude
    k = np.arange(desc.size)
    out *= np.exp(-1j * k * np.angle(f1))
    return out


def descriptor_distance(desc_a, desc_b):
    """Euclidean distance between two descriptor sets.

    Both sets are normalised (see :func:`normalise_descriptors`) and
    then compared by the Euclidean distance between their magnitudes.
    Using magnitudes makes the distance invariant to translation,
    scale, rotation and start point. The two sets must have the same
    length — truncate them to a common ``n_keep`` first.
    """
    a = _validate_descriptors(desc_a)
    b = _validate_descriptors(desc_b)
    if a.size != b.size:
        raise ValueError(
            "descriptor sets must have the same length to compare, "
            f"got {a.size} and {b.size} (truncate to a common n_keep first)"
        )
    norm_a = normalise_descriptors(a)
    norm_b = normalise_descriptors(b)
    return float(np.linalg.norm(np.abs(norm_a) - np.abs(norm_b)))


def match_shape(query_contour, candidates, n_keep=10, n_points=128):
    """Find the best-matching candidate contour for a query contour.

    Every contour is resampled to ``n_points`` points, reduced to its
    ``n_keep`` lowest Fourier descriptors and compared with
    :func:`descriptor_distance`. Returns ``(best_index, distances)``:
    the index of the closest candidate and a float array with the
    distance to every candidate, in order.
    """
    query = _validate_contour(query_contour)
    if not isinstance(candidates, (list, tuple)) or len(candidates) == 0:
        raise ValueError("candidates must be a non-empty list of contours")
    if isinstance(n_keep, bool) or not isinstance(n_keep, (int, np.integer)):
        raise ValueError(f"n_keep must be an integer, got {n_keep!r}")
    n_keep = int(n_keep)
    if n_keep < 2:
        raise ValueError(
            f"n_keep must be at least 2 for matching (scale normalisation "
            f"needs F1), got {n_keep}"
        )
    if n_keep > n_points:
        raise ValueError(
            f"n_keep ({n_keep}) must not exceed n_points ({n_points})"
        )
    query_resampled = resample_contour(query, n_points)
    query_desc = truncate_descriptors(
        fourier_descriptors(query_resampled), n_keep
    )
    distances = []
    for candidate in candidates:
        cand_resampled = resample_contour(
            _validate_contour(candidate), n_points
        )
        cand_desc = truncate_descriptors(
            fourier_descriptors(cand_resampled), n_keep
        )
        distances.append(descriptor_distance(query_desc, cand_desc))
    distances = np.asarray(distances, dtype=float)
    return int(np.argmin(distances)), distances
