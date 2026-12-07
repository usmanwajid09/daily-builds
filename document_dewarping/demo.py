"""Demo: curl a synthetic document, then dewarp it and compare MAE.

Runnable from any directory:
    python document_dewarping/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from document_dewarping import (
    dewarp_document,
    displacement_profile,
    make_document,
    mean_absolute_error,
    warp_document,
)


def main():
    flat = make_document(height=160, width=200)
    profile = displacement_profile(flat.shape[1], amplitude=18.0, kind="sine")
    curled = warp_document(flat, profile)
    restored = dewarp_document(curled, profile)
    print(f"Document shape: {flat.shape}, max curl displacement: {profile.max():.1f} px")
    print(f"MAE vs flat original: curled {mean_absolute_error(curled, flat):.2f} "
          f"-> dewarped {mean_absolute_error(restored, flat):.2f} (0-255)")


if __name__ == "__main__":
    main()
