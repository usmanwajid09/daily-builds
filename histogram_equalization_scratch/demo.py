"""Demo: equalize a low-contrast synthetic image."""
import numpy as np
try:
    from .histogram_equalization_scratch import contrast_metrics, equalize_histogram
except ImportError:
    from histogram_equalization_scratch import contrast_metrics, equalize_histogram

def main():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:64, 0:64]
    img = 0.45 + 0.08 * np.sin(xx / 9.0) + 0.05 * np.cos(yy / 7.0) + rng.normal(0, 0.01, (64, 64))
    img = np.clip(img, 0, 1)                      # washed out, narrow range
    out = equalize_histogram(img)
    for name, im in [("before", img), ("after ", out)]:
        m = contrast_metrics(im)
        print(f"{name}: mean={m['mean']:.3f} std={m['std']:.3f} entropy={m['entropy_bits']:.2f} bits "
              f"range=[{m['min']:.3f}, {m['max']:.3f}]")

if __name__ == "__main__":
    main()
