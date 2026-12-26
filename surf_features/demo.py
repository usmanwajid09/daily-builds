"""Demo: SURF keypoints/descriptors on synthetic bright blobs."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from surf_features import extract_features

def main():
    img = np.full((90, 120), 30.0)
    yy, xx = np.mgrid[0:90, 0:120]
    for cy, cx, r in [(25, 30, 8), (60, 80, 12), (30, 95, 6)]:
        img[(yy-cy)**2 + (xx-cx)**2 <= r*r] = 230
    keypoints, desc = extract_features(img, threshold=1000)
    print(f"found {len(keypoints)} keypoints, descriptors shape {desc.shape}")
    for (y, x, scale, resp, ori) in keypoints[:10]:
        print(f"  kp (y={y}, x={x}) scale={scale:.2f} response={resp:.1f} "
              f"orientation={np.degrees(ori):.0f}deg")
    if len(desc):
        print(f"descriptor norms: min={np.linalg.norm(desc,axis=1).min():.3f} "
              f"max={np.linalg.norm(desc,axis=1).max():.3f}")

if __name__ == "__main__":
    main()
