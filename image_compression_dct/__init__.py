"""Public API for the image_compression_dct package."""

from image_compression_dct.compression import (
    JPEG_LUMINANCE_TABLE,
    compress,
    dct2,
    dct_matrix,
    idct2,
    psnr,
    quantization_table,
)

__all__ = [
    "JPEG_LUMINANCE_TABLE",
    "compress",
    "dct2",
    "dct_matrix",
    "idct2",
    "psnr",
    "quantization_table",
]
