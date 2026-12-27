"""Demo: bright/dark spots on a slow background gradient."""
import numpy as np
try:
    from .morphological_tophat import blackhat, make_structuring_element, white_tophat
except ImportError:
    from morphological_tophat import blackhat, make_structuring_element, white_tophat

def main():
    rng = np.random.default_rng(0)
    img = np.tile(np.linspace(0.3, 0.6, 64), (64, 1)) + rng.normal(0, 0.01, (64, 64))
    img[12:16, 12:16] = 0.95   # small bright spot
    img[44:48, 44:48] = 0.05   # small dark spot
    img = np.clip(img, 0, 1)
    se = make_structuring_element(9, "disk")
    white, black = white_tophat(img, se), blackhat(img, se)
    print(f"image mean={img.mean():.3f} std={img.std():.3f}")
    print(f"white top-hat: max={white.max():.3f} at {np.unravel_index(np.argmax(white), white.shape)} mean={white.mean():.4f}")
    print(f"black-hat:     max={black.max():.3f} at {np.unravel_index(np.argmax(black), black.shape)} mean={black.mean():.4f}")

if __name__ == "__main__":
    main()
