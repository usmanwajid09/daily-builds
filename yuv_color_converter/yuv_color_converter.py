"""RGB <-> YUV (BT.601) conversion with 4:2:0 chroma subsampling.

YUV separates brightness (luma ``Y``) from colour (chrominance
``U``/``V``). Human vision is far more sensitive to luma detail than
chroma detail, so codecs store chroma at lower resolution -- that is
chroma subsampling. In 4:2:0, one U and one V sample serve each 2x2
block of pixels, cutting the data from 3 samples/pixel to 1.5 while
barely changing how the image looks.

Convention: full-range BT.601 (the analogue YUV definitions, not the
offset/scaled digital YCbCr)::

    Y =  0.299 R + 0.587 G + 0.114 B
    U =  0.492 (B - Y)
    V =  0.877 (R - Y)

    R = Y + 1.140 V
    G = Y - 0.395 U - 0.581 V
    B = Y + 2.032 U

RGB input is an HxWx3 float array in ``[0, 255]``; Y lies in
``[0, 255]`` and U/V roughly in ``[-112, 112]`` / ``[-157, 157]``,
centred on 0 (grey pixels have U = V = 0). Outputs are new float64
arrays; inputs are never modified. Subsampling averages each 2x2
chroma block (box filter); upsampling replicates each chroma sample
back over its 2x2 block (nearest neighbour).
"""

import numpy as np

# Forward (RGB -> YUV) and inverse (YUV -> RGB) BT.601 matrices.
_RGB_TO_YUV = np.array([
    [0.299, 0.587, 0.114],
    [-0.147108, -0.288804, 0.435912],   # 0.492 * (B - Y)
    [0.614777, -0.514799, -0.099978],   # 0.877 * (R - Y)
])
# Inverse of the forward matrix (the textbook rounded form is
# R = Y + 1.140 V, G = Y - 0.395 U - 0.581 V, B = Y + 2.032 U);
# computing it makes the RGB->YUV->RGB round trip exact.
_YUV_TO_RGB = np.linalg.inv(_RGB_TO_YUV)


def _validate_rgb(image, name="image"):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"{name} must be an HxWx3 colour array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 255.0:
        raise ValueError(
            f"{name} values must lie in [0, 255], got range "
            f"[{arr.min():.3g}, {arr.max():.3g}]")
    return arr


def _validate_yuv(image, name="image"):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"{name} must be an HxWx3 YUV array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    if arr[:, :, 0].min() < 0.0 or arr[:, :, 0].max() > 255.0:
        raise ValueError(
            "Y (luma) values must lie in [0, 255], got range "
            f"[{arr[:, :, 0].min():.3g}, {arr[:, :, 0].max():.3g}]")
    if np.abs(arr[:, :, 1:]).max() > 180.0:
        raise ValueError(
            "U/V (chroma) values must lie in about [-180, 180], got "
            f"max magnitude {np.abs(arr[:, :, 1:]).max():.3g}")
    return arr


def _validate_plane(plane, name):
    arr = np.asarray(plane, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be a 2-D plane, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def rgb_to_yuv(image):
    """Convert an HxWx3 RGB image in [0, 255] to BT.601 YUV.

    Returns a float64 HxWx3 array: Y in [0, 255], U/V centred on 0.
    """
    arr = _validate_rgb(image)
    return arr @ _RGB_TO_YUV.T


def yuv_to_rgb(image, clip=True):
    """Convert an HxWx3 BT.601 YUV image back to RGB.

    With ``clip=True`` (default) results are clipped to [0, 255];
    pass ``clip=False`` to see out-of-gamut values as they are.
    """
    arr = _validate_yuv(image)
    rgb = arr @ _YUV_TO_RGB.T
    if clip:
        rgb = np.clip(rgb, 0.0, 255.0)
    return rgb


def subsample_420(yuv):
    """Split YUV into full-resolution Y and half-resolution U, V.

    Chroma is averaged over each 2x2 block (4:2:0). Both image
    dimensions must be even. Returns ``(Y, U, V)`` with Y shape
    ``(H, W)`` and U/V shape ``(H/2, W/2)`` -- 1.5 samples per pixel
    in total instead of 3.
    """
    arr = _validate_yuv(yuv, name="yuv")
    height, width = arr.shape[:2]
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            "4:2:0 subsampling needs even dimensions, got shape "
            f"{arr.shape}")
    y_plane = arr[:, :, 0].copy()
    chroma = arr[:, :, 1:]
    blocks = chroma.reshape(height // 2, 2, width // 2, 2, 2)
    averaged = blocks.mean(axis=(1, 3))
    return y_plane, averaged[:, :, 0], averaged[:, :, 1]


def upsample_420(y_plane, u_plane, v_plane):
    """Rebuild a full-resolution YUV image from 4:2:0 planes.

    Each chroma sample is replicated over its 2x2 block (nearest
    neighbour). ``u_plane``/``v_plane`` must be exactly half the size
    of ``y_plane`` in each dimension.
    """
    y_plane = _validate_plane(y_plane, "y_plane")
    u_plane = _validate_plane(u_plane, "u_plane")
    v_plane = _validate_plane(v_plane, "v_plane")
    expected = (y_plane.shape[0] // 2, y_plane.shape[1] // 2)
    if y_plane.shape[0] % 2 != 0 or y_plane.shape[1] % 2 != 0:
        raise ValueError(
            "y_plane dimensions must be even for 4:2:0, got shape "
            f"{y_plane.shape}")
    if u_plane.shape != expected or v_plane.shape != expected:
        raise ValueError(
            f"u_plane/v_plane must have shape {expected} (half of "
            f"y_plane {y_plane.shape}), got {u_plane.shape} and "
            f"{v_plane.shape}")
    u_full = np.repeat(np.repeat(u_plane, 2, axis=0), 2, axis=1)
    v_full = np.repeat(np.repeat(v_plane, 2, axis=0), 2, axis=1)
    return np.stack([y_plane, u_full, v_full], axis=2)


def chroma_subsample_roundtrip(rgb):
    """RGB -> YUV -> 4:2:0 -> full YUV -> RGB, returning the RGB image.

    The result has the same shape as the input; only chroma detail at
    the 2x2-block scale is lost, luma is untouched.
    """
    yuv = rgb_to_yuv(rgb)
    y_plane, u_plane, v_plane = subsample_420(yuv)
    return yuv_to_rgb(upsample_420(y_plane, u_plane, v_plane))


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
