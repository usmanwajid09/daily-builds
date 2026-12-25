"""Temperature scaling: calibrate classifier logits with one parameter.

A trained classifier is often over-confident: its softmax probabilities
are sharper than its true accuracy.  Temperature scaling (Guo et al.,
2017) divides the logits by a single learned scalar T before the
softmax.  T > 1 softens confidence, T < 1 sharpens it, and because
dividing by a positive T never changes the argmax, accuracy is
untouched.  T is fitted by minimising negative log-likelihood (NLL) on
a held-out set with a golden-section search over log T (NLL is convex
in 1/T, so a bracketing search on log T is reliable and derivative
free).  Calibration quality is reported as Expected Calibration Error
(ECE): bin predictions by confidence and average |accuracy -
confidence| weighted by bin size.
"""

import math

import numpy as np


def _check_logits(logits):
    try:
        arr = np.asarray(logits, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("logits must be a numeric 2-D array") from exc
    if arr.ndim != 2:
        raise ValueError(f"logits must be 2-D (n_samples, n_classes), "
                         f"got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError("logits need at least 1 sample and 2 classes")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must all be finite (no NaN or inf)")
    return arr


def _check_labels(labels, n_samples, n_classes):
    try:
        arr = np.asarray(labels)
    except (TypeError, ValueError) as exc:
        raise ValueError("labels must be a 1-D array of class indices") from exc
    if arr.ndim != 1 or arr.shape[0] != n_samples:
        raise ValueError(f"labels must be 1-D with {n_samples} entries, "
                         f"got shape {arr.shape}")
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        # Accept integral floats like 2.0, reject 1.5 / strings / bools.
        try:
            as_float = arr.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("labels must be integer class indices") from exc
        if arr.dtype == bool or not np.all(np.isfinite(as_float)) \
                or not np.all(as_float == np.round(as_float)):
            raise ValueError("labels must be integer class indices")
        arr = as_float.astype(int)
    if arr.min() < 0 or arr.max() >= n_classes:
        raise ValueError(f"labels must be in [0, {n_classes}), "
                         f"got range [{arr.min()}, {arr.max()}]")
    return arr.astype(int)


def _check_temperature(temperature):
    if isinstance(temperature, bool) \
            or not isinstance(temperature, (int, float, np.floating)) \
            or not math.isfinite(float(temperature)) \
            or float(temperature) <= 0:
        raise ValueError(f"temperature must be a positive finite number, "
                         f"got {temperature!r}")
    return float(temperature)


def softmax(logits, temperature=1.0):
    """Row-wise softmax of ``logits / temperature`` (numerically stable)."""
    arr = _check_logits(logits)
    t = _check_temperature(temperature)
    scaled = arr / t
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits, labels, temperature=1.0):
    """Mean negative log-likelihood of the true labels at temperature T."""
    arr = _check_logits(logits)
    y = _check_labels(labels, arr.shape[0], arr.shape[1])
    t = _check_temperature(temperature)
    scaled = arr / t
    # log-sum-exp per row, minus the true class's scaled logit.
    row_max = scaled.max(axis=1)
    lse = row_max + np.log(np.exp(scaled - row_max[:, None]).sum(axis=1))
    return float(np.mean(lse - scaled[np.arange(len(y)), y]))


def expected_calibration_error(probs, labels, n_bins=10):
    """ECE of predicted probabilities: weighted |accuracy - confidence|.

    Predictions are binned by their top-class confidence into
    ``n_bins`` equal-width bins over (0, 1]; empty bins contribute 0.
    """
    try:
        arr = np.asarray(probs, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("probs must be a numeric 2-D array") from exc
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"probs must be 2-D (n_samples, n_classes>=2), "
                         f"got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or arr.min() < 0 or arr.max() > 1:
        raise ValueError("probs must be finite values in [0, 1]")
    if not np.allclose(arr.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each row of probs must sum to 1")
    y = _check_labels(labels, arr.shape[0], arr.shape[1])
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) \
            or not 1 <= int(n_bins) <= 100:
        raise ValueError(f"n_bins must be an integer in [1, 100], "
                         f"got {n_bins!r}")
    n_bins = int(n_bins)
    confidence = arr.max(axis=1)
    correct = (arr.argmax(axis=1) == y).astype(float)
    # Bin index: confidence in (i/n_bins, (i+1)/n_bins]; 0 goes to bin 0.
    idx = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean()
                                     - confidence[mask].mean())
    return float(ece)


def fit_temperature(logits, labels, bounds=(0.05, 20.0), tol=1e-6):
    """Learn T minimising NLL, by golden-section search over log T."""
    arr = _check_logits(logits)
    y = _check_labels(labels, arr.shape[0], arr.shape[1])
    try:
        lo, hi = bounds
    except (TypeError, ValueError) as exc:
        raise ValueError("bounds must be a (low, high) pair") from exc
    lo, hi = _check_temperature(lo), _check_temperature(hi)
    if lo >= hi:
        raise ValueError(f"bounds must satisfy low < high, got {bounds!r}")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) \
            or not math.isfinite(tol) or tol <= 0:
        raise ValueError(f"tol must be a positive finite number, got {tol!r}")

    def objective(log_t):
        return nll(arr, y, math.exp(log_t))

    a, b = math.log(lo), math.log(hi)
    inv_phi = (math.sqrt(5) - 1) / 2  # 0.618...
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc, fd = objective(c), objective(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = objective(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = objective(d)
    return float(math.exp((a + b) / 2))


def calibrate(logits, labels, n_bins=10):
    """Fit T and report NLL / ECE / accuracy before and after scaling."""
    arr = _check_logits(logits)
    y = _check_labels(labels, arr.shape[0], arr.shape[1])
    temperature = fit_temperature(arr, y)
    before = softmax(arr, 1.0)
    after = softmax(arr, temperature)
    return {
        "temperature": temperature,
        "nll_before": nll(arr, y, 1.0),
        "nll_after": nll(arr, y, temperature),
        "ece_before": expected_calibration_error(before, y, n_bins),
        "ece_after": expected_calibration_error(after, y, n_bins),
        # Argmax is invariant under positive scaling, so this is the
        # accuracy both before and after.
        "accuracy": float(np.mean(arr.argmax(axis=1) == y)),
        "n_samples": int(arr.shape[0]),
        "n_classes": int(arr.shape[1]),
    }
