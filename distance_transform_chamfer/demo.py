"""Demo: distance transform of a disk and a rectangle."""
import numpy as np
try:
    from .distance_transform_chamfer import chamfer_distance_transform, distance_stats, thickest_point
except ImportError:
    from distance_transform_chamfer import chamfer_distance_transform, distance_stats, thickest_point

def main():
    yy, xx = np.mgrid[0:64, 0:64]
    binary = ((yy - 24) ** 2 + (xx - 24) ** 2 <= 18 ** 2) | ((yy > 45) & (yy < 58) & (xx > 8) & (xx < 56))
    d = chamfer_distance_transform(binary)
    stats = distance_stats(binary, d)
    print(f"foreground pixels: {stats['foreground_pixels']}")
    print(f"max distance {stats['max_distance']:.2f} at {stats['max_location']} (thickest {thickest_point(binary)})")
    print(f"mean foreground distance {stats['mean_distance']:.2f}, median {stats['median_distance']:.2f}")

if __name__ == "__main__":
    main()
