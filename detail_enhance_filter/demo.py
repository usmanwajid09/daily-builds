"""Detail enhancement on a synthetic textured image with a sharp edge."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detail_enhance_filter.detail_enhance_filter import detail_enhance


def main():
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:60, 0:80]
    img = 0.45 + 0.08 * np.sin(xx / 2.5) * np.cos(yy / 3.0)  # fine texture
    img[:, 40:] += 0.3                                       # sharp step edge
    img = np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1)
    for boost in (0.0, 1.0, 2.0, 3.0):
        out = detail_enhance(img, boost=boost, sigma_spatial=2.0,
                             sigma_range=0.08)
        texture = out[:, :35].std()      # texture strength away from edge
        edge = out[30, 42] - out[30, 37]  # step height across the edge
        print(f"boost={boost:.0f}  texture std={texture:.4f}  "
              f"edge step={edge:.3f}  range=[{out.min():.2f}, {out.max():.2f}]")


if __name__ == "__main__":
    main()
