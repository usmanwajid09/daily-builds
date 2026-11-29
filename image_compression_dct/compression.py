"""JPEG-style DCT image compression.

A grayscale image is split into 8x8 blocks; each block is transformed
with the 2D discrete cosine transform (DCT-II), quantized with the
standard JPEG luminance table scaled by a quality factor (1-100), then
dequantized and inverse-transformed to reconstruct the image.  Quality
is reported with PSNR against the original and with an estimated
compression ratio (raw bytes vs. one byte per non-zero quantized
coefficient plus a small per-block overhead).

Only NumPy and the standard library are used.
"""

import numpy as np

BLOCK = 8

# Standard JPEG luminance quantization table.
JPEG_LUMINANCE_TABLE = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def _validate_image(image):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _validate_quality(quality):
    if not isinstance(quality, (int, np.integer)) or not 1 <= quality <= 100:
        raise ValueError(f"quality must be an integer in [1, 100], got {quality}")


def dct_matrix(n=BLOCK):
    """Orthonormal DCT-II matrix of size ``n``."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    matrix = np.empty((n, n), dtype=np.float64)
    for k in range(n):
        for i in range(n):
            matrix[k, i] = np.cos((2 * i + 1) * k * np.pi / (2 * n))
    matrix[0, :] *= np.sqrt(1.0 / n)
    matrix[1:, :] *= np.sqrt(2.0 / n)
    return matrix


def dct2(block):
    """2D DCT-II of a square block."""
    block = np.asarray(block, dtype=np.float64)
    if block.ndim != 2 or block.shape[0] != block.shape[1]:
        raise ValueError(f"block must be square 2D, got shape {block.shape}")
    matrix = dct_matrix(block.shape[0])
    return matrix @ block @ matrix.T


def idct2(coeffs):
    """2D inverse DCT (DCT-III) of a square coefficient block."""
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if coeffs.ndim != 2 or coeffs.shape[0] != coeffs.shape[1]:
        raise ValueError(f"coeffs must be square 2D, got shape {coeffs.shape}")
    matrix = dct_matrix(coeffs.shape[0])
    return matrix.T @ coeffs @ matrix


def quantization_table(quality):
    """JPEG luminance table scaled for ``quality`` in [1, 100]."""
    _validate_quality(quality)
    if quality < 50:
        scale = 5000.0 / quality
    else:
        scale = 200.0 - 2.0 * quality
    table = np.floor((JPEG_LUMINANCE_TABLE * scale + 50.0) / 100.0)
    return np.clip(table, 1, 255)


def psnr(original, reconstructed, max_value=255.0):
    """Peak signal-to-noise ratio in dB (inf for identical images)."""
    orig = _validate_image(original)
    recon = np.asarray(reconstructed, dtype=np.float64)
    if recon.shape != orig.shape:
        raise ValueError(
            f"reconstructed shape {recon.shape} != original shape {orig.shape}"
        )
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(max_value ** 2 / mse))


def compress(image, quality=50):
    """Compress and reconstruct a grayscale image at ``quality``.

    Images whose sides are not multiples of 8 are padded by edge
    replication and cropped back after reconstruction.

    Returns ``(reconstructed, info)`` where ``reconstructed`` is the
    decoded image (same shape as the input, values in [0, 255]) and
    ``info`` is a dict with ``psnr_db``, ``compression_ratio``,
    ``nonzero_coefficients``, ``total_coefficients`` and
    ``estimated_bytes``.
    """
    _validate_quality(quality)
    image = _validate_image(image)
    rows, cols = image.shape
    pad_rows = (-rows) % BLOCK
    pad_cols = (-cols) % BLOCK
    padded = np.pad(image, ((0, pad_rows), (0, pad_cols)), mode="edge")
    table = quantization_table(quality)
    matrix = dct_matrix(BLOCK)
    reconstructed = np.empty_like(padded)
    nonzero = 0
    total = 0
    n_blocks = 0
    for r in range(0, padded.shape[0], BLOCK):
        for c in range(0, padded.shape[1], BLOCK):
            block = padded[r : r + BLOCK, c : c + BLOCK] - 128.0
            coeffs = matrix @ block @ matrix.T
            quantized = np.round(coeffs / table)
            nonzero += int(np.count_nonzero(quantized))
            total += quantized.size
            n_blocks += 1
            decoded = matrix.T @ (quantized * table) @ matrix + 128.0
            reconstructed[r : r + BLOCK, c : c + BLOCK] = decoded
    reconstructed = np.clip(reconstructed[:rows, :cols], 0, 255)
    # One byte per non-zero coefficient plus one byte of overhead per block.
    estimated_bytes = nonzero + n_blocks
    raw_bytes = rows * cols
    ratio = raw_bytes / max(1, estimated_bytes)
    info = {
        "psnr_db": psnr(image, reconstructed),
        "compression_ratio": float(ratio),
        "nonzero_coefficients": nonzero,
        "total_coefficients": total,
        "estimated_bytes": int(estimated_bytes),
    }
    return reconstructed, info
